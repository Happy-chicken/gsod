"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    depth                     view 0 -> Depth Anything V2 (frozen), aligned to
                              metric depth on the floor (encoders/depth.py)
    decode_objects            object slot -> box on the floor at its anchor ->
                              sketch Gaussians in it, fainter as its attention
                              shrinks -> lifted from view 0 -> refined Gaussians
                              (all in ObjectDecoder, decoders/objects.py)
    decode_background         background slot -> flat Gaussians on the floor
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
from gsod.model.decoders.objects import box_corners
from gsod.model.encoders import DepthEncoder, DinoEncoder, align_to_floor
from gsod.model.slot_attention import SlotAttention
from gsod.utils.geometry import SceneFrame, default_intrinsics, points_to_world, scene_frame, to_world
from gsod.utils.splatter import splat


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
        self.depth = DepthEncoder()  # frozen, pretrained: not among networks() (not saved)
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim, input_size, image_size)
        self.bg_decoder = BackgroundDecoder(z_dim, decoder_hidden_dim)

    def networks(self, legacy: bool = False) -> dict[str, nn.Module]:
        """Named networks (checkpoint files). legacy=True (for loading) adds the files of older
        checkpoints: the lifter, now inside ObjDecoder, had its own file there."""
        nets = {
            "Encoder": self.encoder,
            "SlotAttention": self.slot_attention,
            "ObjDecoder": self.obj_decoder,
            "BgDecoder": self.bg_decoder,
        }
        if legacy:
            nets["PixelLifter"] = self.obj_decoder.lifter
        return nets

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(start_dim=2).permute(0, 2, 1)

    def decode_objects(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        image: torch.Tensor,
        depth: torch.Tensor,
        frame: SceneFrame,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        """slots (B, K-1, C), their attention (B, K-1, s*s), token colours (B, s*s, 3), view-0 image
        (B, 3, H, W) and its aligned depth (B, 1, H, W) -> world sketch and refined Gaussians
        (B, K-1, G, ...), the box {"extent" (B, K-1, 3, scene frame), "box" (B, K-1, 8, 3) world
        corners, "anchor_init" (B, K-1, 3) world}, presence (B, K-1)."""
        out = self.obj_decoder(slots, attn, colours, image, depth, frame)
        box = out["box"]
        box = {
            "extent": box["extent"],
            "box": points_to_world(box_corners(box["anchor"], box["extent"]), frame),
            "anchor_init": points_to_world(box["anchor_init"], frame),
        }
        return to_world(out["sketch"], frame), to_world(out["refined"], frame), box, out["presence"]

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
        side = (self.input_size, self.input_size)
        depth = align_to_floor(self.depth(images[:, 0]), attn[:, 0].unflatten(-1, side), frame, self.image_size)
        small = F.interpolate(images[:, 0], size=self.input_size, mode="area")  # (B, 3, s, s)
        colours = small.flatten(2).transpose(1, 2)
        floor = self.decode_background(bg_slot, attn[:, 0], colours, frame)
        sketch, objects, box, presence = self.decode_objects(slots, attn[:, 1:], colours, images[:, 0], depth, frame)

        out = self.render(objects, floor, cam2world, intrinsics)
        out.update(attn=attn, depth=depth, **box)  # attn (B, K, s*s); view-0 depth; extent, box, anchor_init
        out["opacity"] = objects["opacity"]  # (B, K-1, G): the object Gaussians', for the opacity loss
        out["presence"] = presence  # (B, K-1)
        cams = (cam2world, self.image_size, intrinsics, self.near)
        out["rgb_pre"] = splat(self.merge(sketch, floor), *cams)["rgb"]  # the sketch: auxiliary loss, panels
        return out
