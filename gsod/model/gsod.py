"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots
    decode_objects            object slot -> its own frame on the floor at its anchor -> a
                              closed surface in it (a deformed sphere) -> a Gaussian per face,
                              fainter as its attention shrinks, in stages: the sketch (slot
                              alone), the surface (its vertices moved, reading view 0), the
                              points (each Gaussian refined, reading view 0 again)
    decode_background         background slot -> flat Gaussians on the floor
    render                    all Gaussians blended together; masks from the
                              same blending; the earlier stages rendered for the aux losses

Decoders work in view 0's scene frame (utils/geometry.py). Slot 0 is the
background.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ObjectDecoder
from gsod.model.decoders.objects import frame_arrow
from gsod.model.encoders import DinoEncoder, UNetEncoder
from gsod.model.slot_attention import SlotAttention
from gsod.utils.geometry import SceneFrame, default_intrinsics, points_to_world, scene_frame, to_world
from gsod.utils.splatter import splat

# Views the earlier stages' renders (the sketch, each surface step) cover in training: view 0 and the next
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
        self.pixel_encoder = UNetEncoder(z_dim)  # view 0's pixel features, for the object decoder's PixelLifter reads
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, decoder_hidden_dim, image_size)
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
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        tokens: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
        choice: torch.Tensor | None = None,
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        """slots (B, K-1, C), their attention (B, K-1, s*s), encoder tokens (B, s*s, C), token colours
        (B, s*s, 3), view 0
        -> each stage's scene-frame Gaussians (B, K-1, G, ...), the final ones last; the pose
        {"scale" (B, K-1, 3, scene frame), "arrow" (B, K-1, 2, 3) world +x arrow, "anchor_init"
        (B, K-1, 3) world, "presence" (B, K-1), "surface_offset" (B, K-1),
        "sketch_mesh", "surface_mesh" (B, K-1, V, 3) world vertices, "canonical_mesh" the surface's
        canonical coordinates (faces: obj_decoder.mesh.faces)}."""
        stages, pose = self.obj_decoder(slots, attn, tokens, colours, frame, self.pixel_encoder(image), choice)
        pose = {
            "scale": pose["scale"],
            "arrow": points_to_world(frame_arrow(pose["anchor"], pose["scale"], pose["yaw"]), frame),
            "anchor_init": points_to_world(pose["anchor_init"], frame),
            "presence": pose["presence"],
            "yaw_logits": pose["yaw_logits"],
            "surface_offset": pose["surface_offset"],
            "sketch_mesh": points_to_world(pose["sketch_mesh"], frame),
            "surface_mesh": points_to_world(pose["surface_mesh"], frame),
            "canonical_mesh": pose["canonical_mesh"],
        }
        return stages, pose

    @torch.no_grad()
    def choose_yaws(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        tokens: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        floor: dict[str, torch.Tensor],
        images: torch.Tensor,
        cam2world: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Each object's yaw hypothesis (B, K-1): the one whose sketch best renders its pixels (where any
        hypothesis draws it), every view. Two splats: the floor once, every hypothesis's objects at once."""
        floor = {name: value.detach() for name, value in floor.items()}
        bg = splat(floor, cam2world, self.image_size, intrinsics, self.near)["rgb"]  # (B, V, 3, H, W)
        sketches = self.obj_decoder.candidates(slots, attn, tokens, colours, frame)
        worlds = [to_world(sketch, frame) for sketch in sketches]
        every = {name: torch.stack([w[name].flatten(1, 2) for w in worlds]) for name in worlds[0]}  # (n, B, K*F, ...)
        n_obj, n_gauss = worlds[0]["mu"].shape[1:3]
        ids = torch.arange(n_obj, device=images.device).repeat_interleave(n_gauss)
        features = torch.cat([every["rgb"], F.one_hot(ids, n_obj).float().expand(*every["rgb"].shape[:2], -1, -1)], -1)
        cams = (cam2world.expand(len(worlds), *cam2world.shape), self.image_size, intrinsics, self.near)
        out = splat(every, *cams, features=features)  # (n, B, V, 3 + K-1, H, W)
        # Over the floor: it lies under every object, so never in front of one.
        rgb = out["features"][:, :, :, :3] + (1.0 - out["alpha"]) * bg
        error = (rgb - images).square().mean(3)  # (n, B, V, H, W)
        owned = out["features"][:, :, :, 3:].amax(0)  # (B, V, K-1, H, W)
        return torch.einsum("bvkhw,nbvhw->bkn", owned, error).argmin(-1)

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
        all sorted and blended together; out of training, per-slot masks from the same blending."""
        b, n_obj, n_gauss = objects["mu"].shape[:3]
        every = self.merge(objects, floor)
        cams = (cam2world, self.image_size, intrinsics, self.near)
        out = splat(every, *cams)
        image = out["rgb"]
        if self.training:  # the losses need the image alone
            return {"rgb": image}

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
        the images (None: the default camera) -> render outputs (B, ...), attention and poses."""
        if intrinsics is None:
            intrinsics = self.default_intrinsics(cam2world)
        tokens = self.encode(images[:, 0])  # DINO
        frame = scene_frame(cam2world[:, 0], intrinsics[:, 0], self.image_size)
        bg_slot, slots, attn = self.slot_attention(tokens)
        small = F.interpolate(images[:, 0], size=self.input_size, mode="area")  # (B, 3, s, s)
        colours = small.flatten(2).transpose(1, 2)
        floor = self.decode_background(bg_slot, attn[:, 0], colours, frame)
        choice = None
        if self.training:  # Unicorn: train on each object's best yaw hypothesis
            choice = self.choose_yaws(slots, attn[:, 1:], tokens, colours, frame, floor, images, cam2world, intrinsics)
        stages, pose = self.decode_objects(slots, attn[:, 1:], tokens, colours, frame, images[:, 0], choice)
        *earlier, objects = stages  # the sketch, each surface step; the points

        out = self.render(to_world(objects, frame), floor, cam2world, intrinsics)
        out.update(attn=attn, **pose)  # attn (B, K, s*s); scale, arrow, anchor_init, presence, yaw_logits
        if choice is not None:
            out["yaw_choice"] = choice
        out["opacity"] = objects["opacity"]  # (B, K-1, G): the object Gaussians', for the opacity loss
        views = AUX_VIEWS if self.training else cam2world.shape[1]
        # Each earlier stage's render (B, stages, V', 3, H, W), for the aux losses: one splat for them all.
        worlds = [self.merge(to_world(g, frame), floor) for g in earlier]
        every = {name: torch.stack([w[name] for w in worlds]) for name in worlds[0]}  # (stages, B, N, ...)
        cams = cam2world[:, :views].expand(len(worlds), -1, -1, -1, -1)
        rgb = splat(every, cams, self.image_size, intrinsics[:, :views], self.near)["rgb"]
        out["rgb_aux"] = rgb.transpose(0, 1)
        return out
