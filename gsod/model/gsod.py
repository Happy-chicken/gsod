"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    decode_objects            object slot -> box on the floor at its anchor -> Gaussians in
                              it, fainter as its attention shrinks, in stages: the sketch's
                              superquadric parts (slot alone), the parts refined (reading
                              view 0), the Gaussians on their surfaces (reading it again)
    decode_background         background slot -> flat Gaussians on the floor
    render                    all Gaussians blended together; masks from the
                              same blending; the earlier stages rendered for the aux losses

Decoders work in view 0's scene frame (utils/geometry.py). Slot 0 is the
background.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ObjectDecoder
from gsod.model.decoders.objects import HALF_SPACING, SURFACE_SAMPLES, box_corners
from gsod.model.encoders import DinoEncoder, UNetEncoder
from gsod.model.slot_attention import SlotAttention
from gsod.utils.geometry import SceneFrame, default_intrinsics, points_to_world, scene_frame, to_world
from gsod.utils.splatter import splat

# Views the earlier stages' renders (the sketch's parts, the refined ones) cover in training: view 0 and the next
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
        parts_per_slot: int,
        decoder_hidden_dim: int,
        focal_ratio: tuple[float, float],
        near: float,
    ):
        """num_slots: K, the background slot included; parts_per_slot: superquadric parts per slot
        (SURFACE_SAMPLES Gaussians on each in the end)."""
        super().__init__()
        assert num_slots >= 2, "num_slots counts the background; need >= 2"
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.focal_ratio = tuple(focal_ratio)  # the default camera, for views without their own K
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.pixel_encoder = UNetEncoder(z_dim)  # view 0's pixel features, for the object decoder's PixelLifter reads
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, parts_per_slot, decoder_hidden_dim, image_size)
        self.bg_decoder = BackgroundDecoder(z_dim, decoder_hidden_dim)

    def networks(self) -> dict[str, nn.Module]:
        """Named networks (checkpoint files)."""
        return {
            "Encoder": self.encoder,
            "SlotAttention": self.slot_attention,
            "ObjDecoder": self.obj_decoder,
            "BgDecoder": self.bg_decoder,
            "PixelEncoder": self.pixel_encoder,
        }

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(start_dim=2).permute(0, 2, 1)

    def decode_objects(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame, image: torch.Tensor
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        """slots (B, K-1, C), their attention (B, K-1, s*s), token colours (B, s*s, 3), view 0
        -> each stage's scene-frame Gaussians (B, K-1, G, ...), the final ones last; the box
        {"extent" (B, K-1, 3, scene frame), "box" (B, K-1, 8, 3) world corners, "anchor_init"
        (B, K-1, 3) world, "presence" (B, K-1)}; the parts' "overlap", "enter", "parsimony" (B, K-1) and "eps" (B, K-1, P, 2)."""
        stages, box = self.obj_decoder(slots, attn, colours, frame, image, self.pixel_encoder(image))
        box = {
            "extent": box["extent"],
            "box": points_to_world(box_corners(box["anchor"], box["extent"]), frame),
            "anchor_init": points_to_world(box["anchor_init"], frame),
            "presence": box["presence"],
            "overlap": box["overlap"],
            "enter": box["enter"],
            "parsimony": box["parsimony"],
            "eps": box["eps"],
        }
        return stages, box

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
        the images (None: the default camera) -> render outputs (B, ...), attention and boxes."""
        if intrinsics is None:
            intrinsics = self.default_intrinsics(cam2world)
        tokens = self.encode(images[:, 0])  # DINO
        frame = scene_frame(cam2world[:, 0], intrinsics[:, 0], self.image_size)
        bg_slot, slots, attn = self.slot_attention(tokens)
        small = F.interpolate(images[:, 0], size=self.input_size, mode="area")  # (B, 3, s, s)
        colours = small.flatten(2).transpose(1, 2)
        floor = self.decode_background(bg_slot, attn[:, 0], colours, frame)
        stages, box = self.decode_objects(slots, attn[:, 1:], colours, frame, images[:, 0])
        *earlier, objects = stages  # the sketch's parts, the refined parts (as surfels); the Gaussians

        out = self.render(to_world(objects, frame), floor, cam2world, intrinsics)
        out.update(attn=attn, **box)  # attn (B, K, s*s); extent, box, anchor_init, presence, overlap, enter, parsimony, eps
        out["opacity"] = objects["opacity"]  # (B, K-1, G): the object Gaussians', for the opacity loss
        cams = (cam2world, self.image_size, intrinsics, self.near)
        if self.training:
            cams = (cam2world[:, :AUX_VIEWS], self.image_size, intrinsics[:, :AUX_VIEWS], self.near)
        # Each earlier stage's render (B, stages, V', 3, H, W), for the aux losses.
        out["rgb_aux"] = torch.stack([splat(self.merge(to_world(g, frame), floor), *cams)["rgb"] for g in earlier], 1)
        if not self.training:  # eval diagnostics: do the parts carry the shape?
            out.update(self.part_diagnostics(earlier[-1], objects, out["eps"], frame, cams))
        return out

    @staticmethod
    def part_diagnostics(
        parts: dict[str, torch.Tensor],
        gaussians: dict[str, torch.Tensor],
        eps: torch.Tensor,
        frame: SceneFrame,
        cams: tuple,
    ) -> dict[str, torch.Tensor]:
        """The refined parts as surfels and the final Gaussians (B, K, P*S, ...; surface point j of part i
        at i*S + j in both) -> "rgb_parts" (B, 2, V, 3, H, W): both rendered alone, each part its own
        colour; per scene (B,), opacity-weighted means: "part_stretch", a Gaussian's largest scale over
        its part's surfel half width (the half spacing there); "part_offset", its distance from its
        surface point, in spacings; "part_gap", the distance from a part's centre to the nearest other
        part's, in its mean half axes (< 1: piled into each other); the parts' shape exponents eps
        (B, K, P, 2) -> "part_eps1", "part_eps2", their opacity-weighted means (1 ellipsoid, -> 0.1 box);
        "part_active", opaque parts (opacity > 0.5) per slot with any."""
        n = gaussians["mu"].shape[2]
        index = torch.arange(n, device=gaussians["mu"].device) // SURFACE_SAMPLES
        hue = (index * (math.sqrt(5.0) - 1.0) / 2.0) % 1.0  # golden-ratio steps: neighbours far apart
        palette = 0.5 + 0.5 * torch.cos(2.0 * math.pi * (hue[:, None] + hue.new_tensor([0.0, 1.0, 2.0]) / 3.0))

        def by_part(g: dict[str, torch.Tensor]) -> torch.Tensor:
            g = {**g, "rgb": palette.expand_as(g["rgb"]), "sh1": torch.zeros_like(g["sh1"])}
            return splat({name: value.flatten(1, 2) for name, value in to_world(g, frame).items()}, *cams)["rgb"]

        def mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:  # (B, ...) -> (B,), weighted by w
            return (x * w).flatten(1).sum(-1) / w.flatten(1).sum(-1).clamp_min(torch.finfo(w.dtype).eps)

        width = parts["scale"][..., 0]  # HALF_SPACING x mean half axis, at each surface point
        opacity = gaussians["opacity"]
        stretch = gaussians["scale"].amax(-1) / width
        offset = (gaussians["mu"] - parts["mu"]).norm(dim=-1) / (2.0 * width)
        centres = parts["mu"].unflatten(2, (-1, SURFACE_SAMPLES)).mean(3)  # (B, K, P, 3)
        size = width.unflatten(2, (-1, SURFACE_SAMPLES))[..., 0] / HALF_SPACING  # mean half axis (B, K, P)
        dist = torch.cdist(centres.flatten(0, 1), centres.flatten(0, 1)).unflatten(0, centres.shape[:2])
        dist = dist + torch.diag(torch.full_like(dist[0, 0, :, 0], float("inf")))
        gap = dist.amin(-1) / size
        part_opacity = parts["opacity"].unflatten(2, (-1, SURFACE_SAMPLES))[..., 0]  # (B, K, P)
        active = (part_opacity > 0.5).sum(-1).float()  # (B, K)
        shown = (active > 0).float()
        return {
            "rgb_parts": torch.stack([by_part(parts), by_part(gaussians)], 1),
            "part_stretch": mean(stretch, opacity),
            "part_offset": mean(offset, opacity),
            "part_gap": mean(gap, part_opacity),
            "part_eps1": mean(eps[..., 0], part_opacity),
            "part_eps2": mean(eps[..., 1], part_opacity),
            "part_active": mean(active, shown),
        }
