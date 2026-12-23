"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots; with its pixel features
                              and colours: the ImageMaps both decoders read, in view 0's frame
    obj_decoder               object slot -> box on the floor at its anchor -> Gaussians in
                              it, fainter as its attention shrinks, in stages: the sketch
                              (slot alone), the refine (reading view 0), the grid
                              (a Gaussian per cell of a grid tiling a box fitted
                              to the refine, the cells finer where the refine is)
    bg_decoder                background slot -> flat Gaussians on the floor
    render (renderer.py)      all Gaussians blended together; in training, the earlier
                              stages rendered for the aux losses

Decoders work in view 0's scene frame (structures/frame.py). Slot 0 is the
background.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders import BackgroundDecoder, ImageMaps, ObjectDecoder
from gsod.model.encoders import DinoEncoder, ResUNetEncoder
from gsod.model.renderer import Rendered, render
from gsod.model.slot_attention import SlotAttention
from gsod.structures import Cameras, Gaussians, ObjectBox, SceneFrame


@dataclass
class ModelOutput:
    """Each stage's world object Gaussians (B, K-1, G, ...), the final ones last (opacity 0: no Gaussian), world
    background (B, M, ...), and their render; slot attention attn (B, K, s*s); view 0's frame,
    the object slots' boxes in it (B, K-1), their grids' boxes (B, K-1) and how present each slot is (B, K-1)."""

    stages: list[Gaussians]
    background: Gaussians
    rendered: Rendered
    attn: torch.Tensor
    frame: SceneFrame
    box: ObjectBox
    grid_box: ObjectBox
    presence: torch.Tensor

    @property
    def objects(self) -> Gaussians:
        """The final object Gaussians (B, K-1, G, ...)."""
        return self.stages[-1]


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
        (the grid's in the end: as many as its cells, by object)."""
        super().__init__()
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)  # for slot attention
        self.pixel_encoder = ResUNetEncoder(z_dim)  # view 0's pixel features (H/4), for the PixelLifter reads
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim)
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

    def cameras(self, cam2world: torch.Tensor, intrinsics: torch.Tensor) -> Cameras:
        """cam2world (B, V, 4, 4), K (B, V, 3, 3) -> the Cameras the model renders with."""
        return Cameras(cam2world, intrinsics, self.image_size, self.near)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> DINO encoder tokens (B, s*s, C), s = input_size."""
        return self.encoder(images).flatten(2).transpose(1, 2)

    def forward(self, images: torch.Tensor, cam2world: torch.Tensor, intrinsics: torch.Tensor) -> ModelOutput:
        """images (B, V, 3, H, W) in [0, 1], cam2world (B, V, 4, 4), K (B, V, 3, 3) in pixels of
        the images -> the final Gaussians and their render, attention and boxes."""
        image = images[:, 0]
        cams = self.cameras(cam2world, intrinsics)
        frame = SceneFrame.from_view0(cams)
        bg_slot, slots, attn = self.slot_attention(self.encode(image))
        small = F.interpolate(image, size=self.input_size, mode="area")  # (B, 3, s, s)
        maps = ImageMaps(image, self.pixel_encoder(image), small.flatten(2).transpose(1, 2), attn)
        background = self.bg_decoder(bg_slot, maps, frame).place(frame)
        # Scene frame; the stages: the sketch, the refine, the grid.
        stages, box, grid_box, presence = self.obj_decoder(slots, maps, frame)
        stages = [g.to_world(frame) for g in stages]
        rendered = render(stages, background, cams, self.training)
        return ModelOutput(stages, background, rendered, attn, frame, box, grid_box, presence)
