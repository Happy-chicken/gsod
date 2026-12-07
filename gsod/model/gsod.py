"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    decode_objects            object slot -> box on the floor at its anchor -> Gaussians in
                              it, fainter as its attention shrinks, in stages: the sketch
                              (slot alone), the refined (reading view 0)
    decode_background         background slot -> flat Gaussians on the floor
    splatter                  view-0 pixel features + every slot -> a Gaussian per pixel, owned by a
                              slot; prior: the refined objects + floor rendered into view 0 (each
                              slot's share, depth). Off for the first SPLAT_START of training, then
                              on with a probability rising to 1 at SPLAT_FULL (cosine)
    render                    all Gaussians blended together; masks from the
                              same blending; sketch + floor (and refined + floor, when the splatter
                              is on) rendered for the aux losses

Decoders work in view 0's scene frame (structures/frame.py). Slot 0 is the
background.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ObjectDecoder, SplatterDecoder
from gsod.model.decoders.splatter import ground_depth
from gsod.model.encoders import DinoEncoder, UNetEncoder
from gsod.model.slot_attention import SlotAttention
from gsod.structures import Gaussians, SceneFrame
from gsod.utils.geometry import default_intrinsics
from gsod.utils.schedule import cosine
from gsod.utils.splatter import splat

# Views the aux renders cover in training: view 0 and the next
# (a random novel view: training shuffles the others). Every view in eval.
AUX_VIEWS = 2
# Fractions of training: the splatter off before SPLAT_START, always on from SPLAT_FULL.
SPLAT_START, SPLAT_FULL = 0.2, 0.5


class GSODModel(nn.Module):
    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        input_size: int,
        z_dim: int,
        num_slots: int,
        attn_iter: int,
        gaussians_per_slot: int,
        decoder_hidden_dim: int,
        focal_ratio: tuple[float, float],
        near: float,
    ):
        """num_slots: K, the background slot included."""
        super().__init__()
        assert num_slots >= 2, "num_slots counts the background; need >= 2"
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.focal_ratio = tuple(focal_ratio)  # the default camera, for views without their own K
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.pixel_encoder = UNetEncoder(z_dim)  # view 0's pixel features: the refine reads, the splatter
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim, image_size)
        self.bg_decoder = BackgroundDecoder(z_dim, decoder_hidden_dim)
        self.splatter = SplatterDecoder(z_dim, decoder_hidden_dim)
        self.splat_p = 1.0  # probability the splatter is on (training); anneal() sets it

    def networks(self) -> dict[str, nn.Module]:
        """Named networks (checkpoint files)."""
        return {
            "Encoder": self.encoder,
            "SlotAttention": self.slot_attention,
            "ObjDecoder": self.obj_decoder,
            "BgDecoder": self.bg_decoder,
            "PixelEncoder": self.pixel_encoder,
            "Splatter": self.splatter,
        }

    def anneal(self, progress: float) -> None:
        """Fraction of training done -> the splatter's probability of being on."""
        t = (progress - SPLAT_START) / (SPLAT_FULL - SPLAT_START)
        self.splat_p = 0.0 if t < 0 else cosine(t, 0.0, 1.0)

    def splatter_on(self) -> bool:
        """Training: on with probability splat_p (a whole batch); eval: once it has been on."""
        return float(torch.rand(())) < self.splat_p if self.training else self.splat_p > 0

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(start_dim=2).permute(0, 2, 1)

    def decode_objects(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[list[Gaussians], dict[str, torch.Tensor]]:
        """slots (B, K-1, C), their attention (B, K-1, s*s), token colours (B, s*s, 3), view 0 and its pixel
        features -> each stage's scene-frame Gaussians (B, K-1, G, ...), the final ones last; the box
        {"extent" (B, K-1, 3, scene frame), "box" (B, K-1, 8, 3) world corners, "anchor_init"
        (B, K-1, 3) world, "presence" (B, K-1)}."""
        stages, box = self.obj_decoder(slots, attn, colours, frame, image, features)
        return stages, {
            "extent": box.per_scene(box.extent),
            "box": frame.points_to_world(box.per_scene(box.corners())),
            "anchor_init": frame.points_to_world(box.per_scene(box.anchor_init)),
            "presence": box.per_scene(box.presence),
        }

    def decode_background(
        self, bg_slot: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame
    ) -> Gaussians:
        """Background slots (B, C), attention (B, s*s), token colours
        (B, s*s, 3) -> world floor Gaussians (B, M, ...)."""
        return self.bg_decoder(bg_slot, attn, colours, frame).to_world(frame, rotate=False)

    @staticmethod
    def merge(objects: Gaussians, floor: Gaussians, splatter: Gaussians | None = None) -> Gaussians:
        """Object (B, K-1, G, ...), floor (B, M, ...) [and splatter (B, P, ...)] Gaussians -> every Gaussian
        (B, N, ...), in that order."""
        parts = [objects.map(lambda v: v.flatten(1, 2)), floor]
        return Gaussians.cat(parts if splatter is None else [*parts, splatter], 1)

    @staticmethod
    def slot_ids(objects: Gaussians, floor: Gaussians) -> torch.Tensor:
        """-> each object and floor Gaussian's slot, one-hot (B, N, K); slot 0 the floor."""
        b, n_obj, n_gauss = objects.mu.shape[:3]
        ids = torch.cat(
            [
                torch.arange(1, n_obj + 1, device=objects.mu.device).repeat_interleave(n_gauss),
                torch.zeros(floor.mu.shape[1], dtype=torch.long, device=objects.mu.device),
            ]
        )
        return F.one_hot(ids, n_obj + 1).float().expand(b, -1, -1)

    @torch.no_grad()
    def refine_prior(
        self, objects: Gaussians, floor: Gaussians, cam2world: torch.Tensor, intrinsics: torch.Tensor, frame: SceneFrame
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """World refined objects (B, K-1, G, ...) and floor (B, M, ...), view 0's camera (B, 4, 4), K (B, 3, 3)
        -> each slot's share of each view-0 pixel (B, K, H, W; slot 0: floor and uncovered), expected depth
        (B, H*W), camera z, scene units; uncovered: the ground_depth."""
        every = self.merge(objects, floor).detach()
        k = objects.mu.shape[1] + 1
        z = ((every.mu - cam2world[:, None, :3, 3]) * cam2world[:, None, :3, 2]).sum(-1, keepdim=True)  # camera z
        feats = torch.cat([self.slot_ids(objects, floor), z], -1)
        out = splat(every, cam2world[:, None], self.image_size, intrinsics[:, None], self.near, features=feats)
        parts, uncovered = out["features"][:, 0], 1.0 - out["alpha"][:, 0, 0]  # (B, K + 1, H, W), (B, H, W)
        share = torch.cat([parts[:, :1] + uncovered[:, None], parts[:, 1:k]], 1)
        ground = ground_depth(frame, self.image_size)
        depth = parts[:, k].flatten(1) / frame.scale[:, None] + uncovered.flatten(1) * ground
        return share, depth

    def default_intrinsics(self, cam2world: torch.Tensor) -> torch.Tensor:
        """cam2world (..., 4, 4) -> the default K (..., 3, 3), for views without their own."""
        k = default_intrinsics(self.image_size, self.focal_ratio).to(cam2world)
        return k.expand(*cam2world.shape[:-2], 3, 3)

    def render(
        self,
        objects: Gaussians,
        floor: Gaussians,
        cam2world: torch.Tensor,
        intrinsics: torch.Tensor,
        splatter: Gaussians | None = None,
        owner: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """World object, floor [and splatter (B, P, ...), its ownership (B, P, K + 1; last: empty)] Gaussians
        rendered into cam2world (B, V, 4, 4) with K (B, V, 3, 3): all sorted and blended together; per-slot
        masks from the same blending."""
        n_obj = objects.mu.shape[1]
        every = self.merge(objects, floor, splatter)
        cams = (cam2world, self.image_size, intrinsics, self.near)
        out = splat(every, *cams)
        image = out["rgb"]

        # Decomposition from the same blending (no gradient): per-slot weights
        # (0 = background and uncovered) and per-object colour contributions.
        with torch.no_grad():
            every = every.detach()
            ids = self.slot_ids(objects, floor)  # (B, N, K)
            if splatter is not None:  # soft, among the slots (the empty share is in the opacity)
                ids = torch.cat([ids, owner[..., :-1] / (1.0 - owner[..., -1:]).clamp_min(1e-6)], 1)
            obj_rgb = (ids[..., 1:, None] * every.rgb[..., None, :]).flatten(-2)
            parts = splat(every, *cams, features=torch.cat([ids, obj_rgb], -1))["features"]
            weights = parts[:, :, : n_obj + 1].clone()
            weights[:, :, 0] += (1.0 - out["alpha"][:, :, 0]).detach()
            slot_rgb = parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
            bg_rgb = splat(floor.detach(), *cams)["rgb"]

        return {
            "rgb": image,  # (B, V, 3, H, W)
            "fg_rgb": slot_rgb.sum(2),
            "slot_rgb": slot_rgb,  # (B, V, K-1, 3, H, W)
            "bg_rgb": bg_rgb,  # the floor alone
            "slot_alpha": weights,  # (B, V, K, H, W), 0 = background
            "mask_idx": weights.argmax(dim=2),  # (B, V, H, W)
        }

    def forward(self, images: torch.Tensor, cam2world: torch.Tensor, intrinsics: torch.Tensor | None = None) -> dict:
        """images (B, V, 3, H, W) in [0, 1], cam2world (B, V, 4, 4), K (B, V, 3, 3) in pixels of
        the images (None: the default camera) -> render outputs (B, ...), attention and boxes."""
        if intrinsics is None:
            intrinsics = self.default_intrinsics(cam2world)
        tokens = self.encode(images[:, 0])  # DINO
        frame = SceneFrame.from_view0(cam2world[:, 0], intrinsics[:, 0], self.image_size)
        bg_slot, slots, attn = self.slot_attention(tokens)
        small = F.interpolate(images[:, 0], size=self.input_size, mode="area")  # (B, 3, s, s)
        colours = small.flatten(2).transpose(1, 2)
        features = self.pixel_encoder(images[:, 0])
        floor = self.decode_background(bg_slot, attn[:, 0], colours, frame)
        stages, box = self.decode_objects(slots, attn[:, 1:], colours, frame, images[:, 0], features)
        sketch, objects = stages
        objects = objects.to_world(frame)

        splatter = owner = None
        if self.splatter_on():
            prior = self.refine_prior(objects, floor, cam2world[:, 0], intrinsics[:, 0], frame)
            every_slot = torch.cat([bg_slot[:, None], slots], 1)
            splatter, owner = self.splatter(features, every_slot, *prior, frame, images[:, 0])
            splatter = splatter.to_world(frame)

        out = self.render(objects, floor, cam2world, intrinsics, splatter, owner)
        out.update(attn=attn, **box)  # attn (B, K, s*s); extent, box, anchor_init, presence
        out["opacity"] = objects.opacity  # (B, K-1, G), for the opacity loss
        cams = (cam2world, self.image_size, intrinsics, self.near)
        if self.training:
            cams = (cam2world[:, :AUX_VIEWS], self.image_size, intrinsics[:, :AUX_VIEWS], self.near)
        # Aux renders (B, 1 or 2, V', 3, H, W): sketch + floor; refined + floor when the splatter is on.
        aux = [sketch.to_world(frame)] + ([objects] if splatter is not None else [])
        out["rgb_aux"] = torch.stack([splat(self.merge(g, floor), *cams)["rgb"] for g in aux], 1)
        if splatter is not None:
            out.update(splat_opacity=splatter.opacity, owner=owner)  # (B, P), (B, P, K + 1)
        return out
