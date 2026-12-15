"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots; with view 0's pixel
                              features, colours and frame: the View0 both decoders read
    obj_decoder               object slot -> box on the floor at its anchor -> Gaussians in
                              it, fainter as its attention shrinks, in stages: the sketch
                              (slot alone), the refine (reading view 0), the grid
                              (a Gaussian per cell of a grid tiling the box)
    bg_decoder                background slot -> flat Gaussians on the floor
    render (renderer.py)      all Gaussians blended together; masks from the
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
from gsod.model.renderer import Render, merge, render
from gsod.model.slot_attention import SlotAttention
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.splatter import splat

# Views the earlier stages' renders (the sketch, the refine) cover in training: view 0 and the next
# (a random novel view: training shuffles the others). Every view in eval.
AUX_VIEWS = 2


@dataclass
class ModelOutput:
    """The final world Gaussians: objects (B, K-1, G, ...), floor (B, M, ...), and their render; view 0 as the
    decoders read it (slot attention, frame); the object slots' boxes in that frame; the refine's and grid's
    opacities (B, K-1, G), for the opacity loss; each earlier stage's render rgb_aux (B, stages, V', 3, H, W)."""

    objects: Gaussians
    floor: Gaussians
    render: Render
    view: View0
    box: ObjectBox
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

        cams = dict(cam2world=cam2world, image_size=self.image_size, intrinsics=intrinsics, near=self.near)
        aux = slice(AUX_VIEWS) if self.training else slice(None)
        aux_cams = {**cams, "cam2world": cam2world[:, aux], "intrinsics": intrinsics[:, aux]}
        objects = objects.to_world(frame)
        return ModelOutput(
            objects=objects,
            floor=floor,
            render=render(objects, floor, cams, self.training),
            view=view,
            box=box,
            opacity=torch.cat([g.opacity for g in stages[1:]], -1),  # all but the sketch's
            rgb_aux=torch.stack([splat(merge(g.to_world(frame), floor), **aux_cams).rgb for g in earlier], 1),
        )
