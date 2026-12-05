"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    decode_objects            object slot -> box on the floor at its anchor -> surface
                              patches in it -> Gaussians on them, fainter as its attention
                              shrinks, in stages: the sketch (slot alone), the parents
                              (reading view 0), the children (SPLIT times as dense a grid)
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
from gsod.model.decoders.objects import box_corners
from gsod.model.encoders import DinoEncoder, UNetEncoder
from gsod.model.slot_attention import SlotAttention
from gsod.utils.geometry import (
    SceneFrame,
    default_intrinsics,
    depth_normals,
    points_to_world,
    quat_rotate,
    scene_frame,
    to_world,
)
from gsod.utils.splatter import splat

# Views the earlier stages' renders (the sketch, the parents) cover in training: view 0 and the next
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
        """num_slots: K, the background slot included; gaussians_per_slot: parents per slot, on the
        patches' grids (SPLIT times as many Gaussians in the end)."""
        super().__init__()
        assert num_slots >= 2, "num_slots counts the background; need >= 2"
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.focal_ratio = tuple(focal_ratio)  # the default camera, for views without their own K
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.pixel_encoder = UNetEncoder(z_dim)  # view 0's pixel features, for the object decoder's PixelLifter reads
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim, image_size)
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
        (B, K-1, 3) world, "presence" (B, K-1)}."""
        stages, box = self.obj_decoder(slots, attn, colours, frame, image, self.pixel_encoder(image))
        box = {
            "extent": box["extent"],
            "box": points_to_world(box_corners(box["anchor"], box["extent"]), frame),
            "anchor_init": points_to_world(box["anchor_init"], frame),
            "presence": box["presence"],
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
        *earlier, objects = stages  # the sketch, the parents; the children

        out = self.render(to_world(objects, frame), floor, cam2world, intrinsics)
        out.update(attn=attn, **box)  # attn (B, K, s*s); extent, box, anchor_init, presence
        out["opacity"] = objects["opacity"]  # (B, K-1, G): the object Gaussians', for the opacity loss
        cams = (cam2world, self.image_size, intrinsics, self.near)
        if self.training:
            cams = (cam2world[:, :AUX_VIEWS], self.image_size, intrinsics[:, :AUX_VIEWS], self.near)
        # Each earlier stage's render (B, stages, V', 3, H, W), for the aux losses.
        out["rgb_aux"] = torch.stack([splat(self.merge(to_world(g, frame), floor), *cams)["rgb"] for g in earlier], 1)
        if not self.training:
            out.update(self.geometry(self.merge(to_world(objects, frame), floor), cam2world, intrinsics))
            out.update(self.patch_diagnostics(objects, floor, frame, cam2world, intrinsics, box["presence"]))
        return out

    @torch.no_grad()
    def geometry(self, every: dict[str, torch.Tensor], cam2world: torch.Tensor, intrinsics: torch.Tensor) -> dict:
        """Eval only. Every world Gaussian (B, N, ...) seen from cam2world (B, V, 4, 4) -> "depth"
        (B, V, 1, H, W), expected along each optical axis; world normal maps (B, V, 3, H, W): "normal",
        the Gaussians' (each its shortest axis, turned towards the camera), and "depth_normal", the
        rendered depth's (its finite differences)."""
        axis = F.one_hot(every["scale"].argmin(-1), 3).to(every["mu"])
        normal = quat_rotate(F.normalize(every["quat"], dim=-1), axis)  # (B, N, 3)
        cam2world = cam2world.to(every["mu"])
        depth, normals = [], []
        for v in range(cam2world.shape[1]):
            eye = every["mu"] - cam2world[:, v, None, :3, 3]  # camera -> Gaussian
            z = (eye * cam2world[:, v, None, :3, 2]).sum(-1, keepdim=True)
            facing = torch.where((eye * normal).sum(-1, keepdim=True) > 0, -normal, normal)
            cams = (cam2world[:, v : v + 1], self.image_size, intrinsics[:, v : v + 1], self.near)
            out = splat(every, *cams, features=torch.cat([facing, z], -1))
            normals.append(F.normalize(out["features"][:, 0, :3], dim=1))  # 0 where nothing is drawn
            depth.append(out["features"][:, 0, 3:] / out["alpha"][:, 0].clamp_min(1e-6))
        depth = torch.stack(depth, 1)
        return {
            "depth": depth,
            "normal": torch.stack(normals, 1),
            "depth_normal": depth_normals(depth, cam2world, intrinsics.to(depth)),
        }

    @torch.no_grad()
    def patch_diagnostics(
        self,
        objects: dict[str, torch.Tensor],
        floor: dict[str, torch.Tensor],
        frame: SceneFrame,
        cam2world: torch.Tensor,
        intrinsics: torch.Tensor,
        presence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Eval only. The final object Gaussians (B, K-1, G, ...) on the patches' n x n grids, scene
        frame; world floor -> "patch_idx" (B, V, H, W): the patch drawing each pixel, 1..P, the same
        index in every object (0: the floor, nothing); per scene, object slots weighted by presence
        (B, K-1): "patch_share_min", the smallest patch's share of its object's surface area, and
        "patch_folded", the share of grid points whose normal turns against their patch's mean one."""
        b, k, g = objects["mu"].shape[:3]
        n_patches = self.obj_decoder.queries.shape[0]
        n = math.isqrt(g // n_patches)
        ids = torch.arange(g, device=objects["mu"].device) // (n * n)
        onehot = F.one_hot(ids, n_patches).float().repeat(k, 1)
        feats = torch.cat([onehot, onehot.new_zeros(floor["mu"].shape[1], n_patches)]).expand(b, -1, -1)
        every = self.merge(to_world(objects, frame), floor)
        drawn = splat(every, cam2world, self.image_size, intrinsics, self.near, features=feats)["features"]
        patch_idx = torch.where(drawn.sum(2) > 0.5, drawn.argmax(2) + 1, 0)

        mu = objects["mu"].view(b, k, n_patches, n, n, 3)
        t_u, t_v = torch.gradient(mu, dim=(-4, -3))
        cross = torch.cross(t_u, t_v, dim=-1)  # area-weighted normals
        area = cross.norm(dim=-1).sum((-2, -1))  # (B, K-1, P)
        share_min = (area / area.sum(-1, keepdim=True).clamp_min(1e-12)).amin(-1)
        mean_normal = cross.sum((-3, -2), keepdim=True)
        folded = ((cross * mean_normal).sum(-1) < 0).float().mean((-3, -2, -1))

        def weighted(x: torch.Tensor) -> torch.Tensor:  # (B, K-1) -> (B,)
            return (presence * x).sum(-1) / presence.sum(-1).clamp_min(1e-6)

        return {"patch_idx": patch_idx, "patch_share_min": weighted(share_min), "patch_folded": weighted(folded)}
