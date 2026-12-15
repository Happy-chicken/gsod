"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots; with view 0's pixel
                              features, colours and frame: the View0 both decoders read
    obj_decoder               object slot -> box on the floor at its anchor -> Gaussians in
                              it, fainter as its attention shrinks, in stages: the sketch
                              (slot alone), the refine (reading view 0), the grid
                              (a Gaussian per cell of a grid tiling the box)
    bg_decoder                background slot -> flat Gaussians on the floor
    render                    all Gaussians blended together; masks from the
                              same blending; the earlier stages rendered for the aux losses

Decoders work in view 0's scene frame (structures/frame.py). Slot 0 is the
background.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ObjectDecoder
from gsod.model.encoders import DinoEncoder, ResUNetEncoder
from gsod.model.slot_attention import SlotAttention
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.splatter import splat, splat_features

# Views the earlier stages' renders (the sketch, the refine) cover in training: view 0 and the next
# (a random novel view: training shuffles the others). Every view in eval.
AUX_VIEWS = 2


@dataclass
class Render:
    """Every view: rgb (B, V, 3, H, W); foreground fg_rgb (B, V, 3, H, W); each object slot's slot_rgb
    (B, V, K-1, 3, H, W); the floor alone bg_rgb (B, V, 3, H, W); per-slot weights slot_alpha (B, V, K, H, W),
    0 = background; their argmax mask_idx (B, V, H, W); in training, each pixel's object weight object_alpha
    (B, V, H, W), with gradient."""

    rgb: torch.Tensor
    fg_rgb: torch.Tensor
    slot_rgb: torch.Tensor
    bg_rgb: torch.Tensor
    slot_alpha: torch.Tensor
    mask_idx: torch.Tensor
    object_alpha: torch.Tensor | None = None


@dataclass
class ModelOutput:
    """The final world Gaussians: objects (B, K-1, G, ...), floor (B, M, ...), and their render; slot attention
    attn (B, K, s*s); the object slots' boxes and view 0's frame they are in; the refine's and grid's opacities
    (B, K-1, G), for the opacity loss; each earlier stage's render rgb_aux (B, stages, V', 3, H, W)."""

    objects: Gaussians
    floor: Gaussians
    render: Render
    attn: torch.Tensor
    box: ObjectBox
    frame: SceneFrame
    opacity: torch.Tensor
    rgb_aux: torch.Tensor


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
        near: float,
    ):
        """num_slots: K, the background slot included; gaussians_per_slot: sketch / refine Gaussians per slot
        (GRID_SIDE^3 grid Gaussians per slot in the end)."""
        super().__init__()
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.pixel_encoder = ResUNetEncoder(z_dim)  # view 0's pixel features (H/4), for the PixelLifter reads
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
        """images (B, 3, H, W) -> DINO encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(2).transpose(1, 2)

    @staticmethod
    def merge(objects: Gaussians, floor: Gaussians) -> Gaussians:
        """Object (B, K-1, G, ...) and floor (B, M, ...) Gaussians -> every Gaussian (B, N, ...), objects first."""
        return Gaussians.cat([objects.map(lambda v: v.flatten(1, 2)), floor], 1)

    def render(
        self,
        objects: Gaussians,
        floor: Gaussians,
        cam2world: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> Render:
        """World object and floor Gaussians rendered into cam2world (B, V, 4, 4) with K (B, V, 3, 3):
        all sorted and blended together; per-slot masks from the same blending."""
        b, n_obj, n_gauss = objects.mu.shape[:3]
        every = self.merge(objects, floor)
        cams = (cam2world, self.image_size, intrinsics, self.near)
        out = splat(every, *cams)
        image = out.rgb
        object_alpha = None
        if self.training:  # each pixel's object weight (B, V, H, W), with gradient, for the pixel entropy
            ones, zeros = every.mu.new_ones(b, n_obj * n_gauss, 1), every.mu.new_zeros(b, floor.mu.shape[1], 1)
            is_object = torch.cat([ones, zeros], 1)  # objects first, as merge puts them
            object_alpha = splat_features(every, *cams, features=is_object).features[:, :, 0]

        # Decomposition from the same blending (no gradient): per-slot weights
        # (0 = floor and uncovered) and per-object colour contributions.
        with torch.no_grad():
            every = every.detach()
            ids = torch.cat(
                [
                    torch.arange(1, n_obj + 1, device=image.device).repeat_interleave(n_gauss),
                    torch.zeros(floor.mu.shape[1], dtype=torch.long, device=image.device),
                ]
            )
            onehot = F.one_hot(ids, n_obj + 1).float().expand(b, -1, -1)  # (B, N, K)
            obj_rgb = (onehot[..., 1:, None] * every.rgb[..., None, :]).flatten(-2)
            parts = splat_features(every, *cams, features=torch.cat([onehot, obj_rgb], -1)).features
            weights = parts[:, :, : n_obj + 1].clone()
            weights[:, :, 0] += (1.0 - out.alpha[:, :, 0]).detach()
            slot_rgb = parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
            bg_rgb = splat(floor.detach(), *cams).rgb

        return Render(
            rgb=image,
            fg_rgb=slot_rgb.sum(2),
            slot_rgb=slot_rgb,
            bg_rgb=bg_rgb,
            slot_alpha=weights,
            mask_idx=weights.argmax(dim=2),
            object_alpha=object_alpha,
        )

    def forward(self, images: torch.Tensor, cam2world: torch.Tensor, intrinsics: torch.Tensor) -> ModelOutput:
        """images (B, V, 3, H, W) in [0, 1], cam2world (B, V, 4, 4), K (B, V, 3, 3) in pixels of
        the images -> the final Gaussians and their render, attention and boxes."""
        image = images[:, 0]
        frame = SceneFrame.from_view0(cam2world[:, 0], intrinsics[:, 0], self.image_size)
        bg_slot, slots, attn = self.slot_attention(self.encode(image))
        small = F.interpolate(image, size=self.input_size, mode="area")  # (B, 3, s, s)
        view = View0(image, self.pixel_encoder(image), small.flatten(2).transpose(1, 2), attn, frame)
        floor = self.bg_decoder(bg_slot, view).aligned_to_world(frame)  # world-aligned: placed, not turned
        stages, box = self.obj_decoder(slots, view)  # scene frame
        *earlier, objects = stages  # the sketch, the refine; the grid

        aux = slice(AUX_VIEWS) if self.training else slice(None)
        aux_cams = (cam2world[:, aux], self.image_size, intrinsics[:, aux], self.near)
        objects = objects.to_world(frame)
        return ModelOutput(
            objects=objects,
            floor=floor,
            render=self.render(objects, floor, cam2world, intrinsics),
            attn=attn,
            box=box,
            frame=frame,
            opacity=torch.cat([g.opacity for g in stages[1:]], -1),  # all but the sketch's
            rgb_aux=torch.stack([splat(self.merge(g.to_world(frame), floor), *aux_cams).rgb for g in earlier], 1),
        )
