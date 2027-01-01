"""Slot model: view 0 -> slots -> Gaussians -> splatted into every view; a
batch of scenes at once.

    encode / slot attention   view 0 -> background slot + K-1 object slots; attention and colours:
                              the ImageMaps both decoders read, in view 0's frame
    codebooks                 object slot -> blocks, each replaced by a code; its mean image colour too
    obj_decoder               object slot -> box on the floor at its anchor -> Gaussians in
                              it, from the slot and its colour alone, fainter as its attention shrinks
    bg_decoder                background slot -> flat Gaussians on the floor
    render (renderer.py)      all Gaussians blended together

Decoders work in view 0's scene frame (structures/frame.py). Slot 0 is the
background.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.codebook import Codebook
from gsod.model.decoders import BackgroundDecoder, ImageMaps, ObjectDecoder, core_weights
from gsod.model.encoders import DinoEncoder
from gsod.model.renderer import Rendered, render
from gsod.model.slot_attention import SlotAttention
from gsod.structures import Cameras, Gaussians, ObjectBox, SceneFrame

AREA_FULL = 0.006  # attention area (fraction of tokens) at which a slot is fully present
NUM_BLOCKS = 8  # per object slot, each with its codebook


@dataclass
class ModelOutput:
    """World object Gaussians (B, K-1, G, ...), world background (B, M, ...), and their render; view 0's
    maps and frame, the object slots' boxes in it (B, K-1) and how present each slot is (B, K-1); the object slots
    (B, K-1, C) and their colours (B, K-1, 3), made of codes; those codes (B, K-1, NUM_BLOCKS + 1), the colour's last;
    the commitment loss."""

    objects: Gaussians
    background: Gaussians
    rendered: Rendered
    maps: ImageMaps
    frame: SceneFrame
    box: ObjectBox
    presence: torch.Tensor
    slots: torch.Tensor
    colours: torch.Tensor
    codes: torch.Tensor
    commitment: torch.Tensor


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
        """num_slots: K, the background slot included."""
        super().__init__()
        self.image_size = tuple(image_size)
        self.input_size = input_size
        self.near = near

        self.encoder = DinoEncoder(z_dim, input_size)
        self.slot_attention = SlotAttention(num_slots, z_dim, attn_iter)
        assert z_dim % NUM_BLOCKS == 0, "the slot size must be a multiple of NUM_BLOCKS"
        self.codebook = Codebook(NUM_BLOCKS, z_dim // NUM_BLOCKS)
        self.colour_codebook = Codebook(1, 3)
        self.obj_decoder = ObjectDecoder(z_dim, gaussians_per_slot, decoder_hidden_dim)
        self.bg_decoder = BackgroundDecoder(z_dim, decoder_hidden_dim)

    def networks(self) -> dict[str, nn.Module]:
        """Named networks (checkpoint files)."""
        return {
            "Encoder": self.encoder,
            "SlotAttention": self.slot_attention,
            "Codebook": self.codebook,
            "ColourCodebook": self.colour_codebook,
            "ObjDecoder": self.obj_decoder,
            "BgDecoder": self.bg_decoder,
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
        maps = ImageMaps(small.flatten(2).transpose(1, 2), attn)
        background = self.bg_decoder(bg_slot, maps, frame).place(frame)
        presence = (attn[:, 1:].detach().mean(-1) / AREA_FULL).clamp(max=1.0)
        # Layer-normed: slots cannot shrink to come nearer the codes.
        blocks = F.layer_norm(slots, slots.shape[-1:]).unflatten(-1, (NUM_BLOCKS, -1))
        blocks, codes, commitment = self.codebook(blocks, presence)
        slots = blocks.flatten(-2)
        colours = core_weights(attn[:, 1:]) @ maps.colours  # each slot's mean image colour (B, K-1, 3)
        colours, colour_codes, _ = self.colour_codebook(colours[..., None, :], presence)
        colours, codes = colours[..., 0, :], torch.cat([codes, colour_codes], -1)
        objects, box = self.obj_decoder(slots, colours, presence, maps, frame)  # scene frame
        objects = objects.to_world(frame)
        rendered = render(objects, background, cams, self.training)
        return ModelOutput(
            objects, background, rendered, maps, frame, box, presence, slots, colours, codes, commitment
        )
