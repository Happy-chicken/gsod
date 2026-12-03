"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    decode_objects            object slot -> box on the floor at its anchor ->
                              Gaussians in it, fainter as its attention shrinks
    decode_background         background slot -> flat Gaussians on the floor
    refine                    REFINE_BLOCKS blocks: each Gaussian reads points around its view-0
                              pixel, its own head decodes on and moves it
    split                     each parent -> SPLIT children (own pixel read, then a head)
    render                    all Gaussians blended together; masks from the
                              same blending

Decoders work in view 0's scene frame (utils/geometry.py). Slot 0 is the
background.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ObjectDecoder
from gsod.model.decoders.objects import REFINE_BLOCKS, box_corners
from gsod.model.encoders import DinoEncoder
from gsod.model.lifter import PixelLifter
from gsod.model.slot_attention import SlotAttention
from gsod.utils.geometry import SceneFrame, default_intrinsics, points_to_world, scene_frame, to_world
from gsod.utils.splatter import splat

# Views the auxiliary renders (sketch, each block's parents) cover in training: view 0 and the next
# (a random novel view: training shuffles the others). Every view in eval.
AUX_VIEWS = 2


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
        """num_slots: K, the background slot included; gaussians_per_slot: parents per slot
        (SPLIT times as many Gaussians in the end)."""
        super().__init__()
        assert num_slots >= 2, "num_slots counts the background; need >= 2"
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.focal_ratio = tuple(focal_ratio)  # the default camera, for views without their own K
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim, image_size)
        self.bg_decoder = BackgroundDecoder(z_dim, decoder_hidden_dim)
        # A sampler per refine block, the last one for the split's children.
        self.lifter = PixelLifter(z_dim, decoder_hidden_dim, input_size, image_size, REFINE_BLOCKS + 1)

    def networks(self) -> dict[str, nn.Module]:
        """Named networks (checkpoint files)."""
        return {
            "Encoder": self.encoder,
            "SlotAttention": self.slot_attention,
            "ObjDecoder": self.obj_decoder,
            "BgDecoder": self.bg_decoder,
            "PixelLifter": self.lifter,
        }

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(start_dim=2).permute(0, 2, 1)

    def decode_objects(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame, image: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict, torch.Tensor, torch.Tensor]:
        """slots (B, K-1, C), their attention (B, K-1, s*s), token colours (B, s*s, 3), view 0
        -> scene-frame Gaussians (B, K-1, G, ...), the box {"extent" (B, K-1, 3, scene
        frame), "box" (B, K-1, 8, 3) world corners, "anchor_init" (B, K-1, 3) world},
        the decoder state, q and p for the refine."""
        local, box, state, q, p = self.obj_decoder(slots, attn, colours, frame, image)
        box = {
            "extent": box["extent"],
            "box": points_to_world(box_corners(box["anchor"], box["extent"]), frame),
            "anchor_init": points_to_world(box["anchor_init"], frame),
        }
        return local, box, state, q, p

    def decode_background(
        self, bg_slot: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame
    ) -> dict[str, torch.Tensor]:
        """Background slots (B, C), attention (B, s*s), token colours
        (B, s*s, 3) -> world floor Gaussians (B, M, ...)."""
        return to_world(self.bg_decoder(bg_slot, attn, colours, frame), frame, rotate=False)

    @staticmethod
    def merge(objects: dict[str, torch.Tensor], floor: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Object (B, K-1, G, ...) and floor (B, M, ...) Gaussians -> every Gaussian (B, N, ...), objects first."""
        return {name: torch.cat([objects[name].flatten(1, 2), floor[name]], 1) for name in objects}

    def default_intrinsics(self, cam2world: torch.Tensor) -> torch.Tensor:
        """cam2world (..., 4, 4) -> the default K (..., 3, 3), for views without their own."""
        k = default_intrinsics(self.image_size, self.focal_ratio).to(cam2world)
        return k.expand(*cam2world.shape[:-2], 3, 3)

    def render(
        self,
        objects: dict[str, torch.Tensor],
        floor: dict[str, torch.Tensor],
        cam2world: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """World object and floor Gaussians rendered into cam2world (B, V, 4, 4) with K (B, V, 3, 3):
        all sorted and blended together; per-slot masks from the same blending."""
        b, n_obj, n_gauss = objects["mu"].shape[:3]
        every = self.merge(objects, floor)
        cams = (cam2world, self.image_size, intrinsics, self.near)
        out = splat(every, *cams)
        image = out["rgb"]

        # Decomposition from the same blending (no gradient): per-slot weights
        # (0 = floor and uncovered) and per-object colour contributions.
        with torch.no_grad():
            every = {name: value.detach() for name, value in every.items()}
            ids = torch.cat(
                [
                    torch.arange(1, n_obj + 1, device=image.device).repeat_interleave(n_gauss),
                    torch.zeros(floor["mu"].shape[1], dtype=torch.long, device=image.device),
                ]
            )
            onehot = F.one_hot(ids, n_obj + 1).float().expand(b, -1, -1)  # (B, N, K)
            obj_rgb = (onehot[..., 1:, None] * every["rgb"][..., None, :]).flatten(-2)
            parts = splat(every, *cams, features=torch.cat([onehot, obj_rgb], -1))["features"]
            weights = parts[:, :, : n_obj + 1].clone()
            weights[:, :, 0] += (1.0 - out["alpha"][:, :, 0]).detach()
            slot_rgb = parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
            bg_rgb = splat({name: value.detach() for name, value in floor.items()}, *cams)["rgb"]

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
        the images (None: the default camera) -> render outputs (B, ...), attention, boxes and
        "compact" (how far the final object Gaussians are from small and opaque)."""
        if intrinsics is None:
            intrinsics = self.default_intrinsics(cam2world)
        tokens = self.encode(images[:, 0])  # DINO
        frame = scene_frame(cam2world[:, 0], intrinsics[:, 0], self.image_size)
        bg_slot, slots, attn = self.slot_attention(tokens)
        small = F.interpolate(images[:, 0], size=self.input_size, mode="area")  # (B, 3, s, s)
        colours = small.flatten(2).transpose(1, 2)
        floor = self.decode_background(bg_slot, attn[:, 0], colours, frame)
        objects, box, state, q, p = self.decode_objects(slots, attn[:, 1:], colours, frame, images[:, 0])  # the sketch
        cams = (cam2world, self.image_size, intrinsics, self.near)
        if self.training:
            cams = (cam2world[:, :AUX_VIEWS], self.image_size, intrinsics[:, :AUX_VIEWS], self.near)

        # Refine: each object Gaussian reads view 0 around its pixel; decoding continues from its q
        # and moves it from where it is. Each block its own sampler, decoder layer and head.
        enc, mid, refined = self.lifter.encode(images[:, 0]), [], objects
        blocks = zip(self.lifter.samplers[:-1], self.obj_decoder.refine_layers, self.obj_decoder.refine_heads)
        for sampler, layer, head in blocks:
            q = self.lifter(sampler, q, refined["mu"], images[:, 0], enc, attn[:, 1:], frame)
            refined, q, p = self.obj_decoder.decode(layer, head, q, p, state, frame, images[:, 0])
            mid.append(splat(self.merge(to_world(refined, frame), floor), *cams)["rgb"])  # auxiliary loss

        # Split: each parent -> SPLIT children, which read view 0 around their parent's pixel first.
        feat, at = self.obj_decoder.spawn(q, refined)
        feat = self.lifter(self.lifter.samplers[-1], feat, at, images[:, 0], enc, attn[:, 1:], frame)
        refined, compact = self.obj_decoder.split(feat, refined, state, frame, images[:, 0])

        out = self.render(to_world(refined, frame), floor, cam2world, intrinsics)
        out.update(attn=attn, **box)  # attn (B, K, s*s); extent, box, anchor_init
        out["compact"] = compact  # the final object Gaussians', for the compact loss
        out["rgb_pre"] = splat(self.merge(to_world(objects, frame), floor), *cams)["rgb"]  # the sketch
        out["rgb_mid"] = torch.stack(mid, 1)  # (B, R, V', 3, H, W): each refine block's parents, auxiliary loss
        return out
