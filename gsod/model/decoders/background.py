"""Background decoder: background slot -> flat Gaussians on the floor.

A 10 x 10 grid of anchors over [-FLOOR_HALF, FLOOR_HALF]^2, each with GAUSSIANS_PER_ANCHOR
flat Gaussians (z = 0); walls are drawn on the far floor. Colour = the
background's mean view-0 colour + MLP(PE(anchor), latent, view-0 azimuth)
residual, which also gives per-Gaussian offsets, sizes and opacity. Nothing is
read per pixel, so the background cannot copy an object. Not rotated with view 0: placed (Gaussians.place).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from gsod.model.decoders.maps import ImageMaps
from gsod.model.layers import logit, positional_encoding, shift_colour
from gsod.structures import Gaussians, SceneFrame
from gsod.structures.frame import FLOOR_HALF, FLOOR_THICKNESS
from gsod.structures.gaussians import IDENTITY_QUAT

ANCHOR_SIDE = 10
GAUSSIANS_PER_ANCHOR = 64
_SPACING = 2.0 * FLOOR_HALF / ANCHOR_SIDE
_PE_BANDS = 8
FLOOR_OPACITY_INIT = 0.95
# Raw output per Gaussian: offset, log size, opacity, rgb residual, sh1; where opacity and sh1 start.
_OUT_SIZES = (2, 2, 1, 3, 9)
_N_OUT = sum(_OUT_SIZES)
_OPACITY, _SH1 = 4, 8


def _anchors() -> torch.Tensor:
    """(A, 3) anchor centres on the floor."""
    lin = torch.linspace(-FLOOR_HALF + 0.5 * _SPACING, FLOOR_HALF - 0.5 * _SPACING, ANCHOR_SIDE)
    y, x = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([x.flatten(), y.flatten(), torch.zeros(x.numel())], -1)


def _cell_pattern() -> torch.Tensor:
    """(G, 2) initial offsets: a sunflower pattern filling one cell."""
    i = torch.arange(GAUSSIANS_PER_ANCHOR, dtype=torch.float32) + 0.5
    r = 0.5 * _SPACING * (i / GAUSSIANS_PER_ANCHOR).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin()], -1)


class BackgroundDecoder(nn.Module):
    """Background slots -> flat Gaussians on the floor, one set per scene."""

    def __init__(self, z_dim: int, hidden_dim: int):
        super().__init__()
        d_in = 3 + 6 * _PE_BANDS + z_dim + 2  # PE(anchor), latent, azimuth
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hidden_dim), nn.ReLU(True), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(True)
        )
        self.to_out = nn.Linear(hidden_dim, GAUSSIANS_PER_ANCHOR * _N_OUT)
        with torch.no_grad():
            self.to_out.weight.mul_(0.1)
            bias = self.to_out.bias.view(GAUSSIANS_PER_ANCHOR, _N_OUT)
            bias.zero_()
            bias[:, _OPACITY] = logit(FLOOR_OPACITY_INIT)
            self.to_out.weight.view(GAUSSIANS_PER_ANCHOR, _N_OUT, -1)[:, _SH1:].zero_()  # view-independent at first
        self.register_buffer("anchors", _anchors(), persistent=False)
        self.register_buffer("pattern", _cell_pattern(), persistent=False)

    def forward(self, latent: torch.Tensor, maps: ImageMaps, frame: SceneFrame) -> Gaussians:
        """Background slots (B, C), view 0's maps (slot-0 attention, colours), its frame -> Gaussians (B, A*G, ...),
        not rotated with view 0, to be placed."""
        b = latent.shape[0]
        attn = maps.attn[:, 0]  # (B, N)
        mean = (attn[..., None] * maps.colours).sum(-2) / attn.sum(-1, keepdim=True).clamp_min(1e-6)  # (B, 3)
        yaw = frame.yaw
        azimuth = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1).to(latent.dtype)
        n_anchor = self.anchors.shape[0]
        pe = positional_encoding(self.anchors / FLOOR_HALF, _PE_BANDS).expand(b, -1, -1)
        scene = torch.cat([latent, azimuth], -1)[:, None].expand(-1, n_anchor, -1)
        feat = self.mlp(torch.cat([pe, scene], -1))
        raw = self.to_out(feat).view(b, n_anchor * GAUSSIANS_PER_ANCHOR, _N_OUT)  # (B, N, _N_OUT)
        offset, log_size, opacity, rgb, sh1 = raw.split(_OUT_SIZES, -1)

        anchors = self.anchors[:, None, :2] + self.pattern  # (A, G, 2)
        xy = anchors.flatten(0, 1) + 0.5 * _SPACING * torch.tanh(offset)
        size = _SPACING / math.sqrt(GAUSSIANS_PER_ANCHOR) * torch.exp(2.0 * torch.tanh(log_size))
        return Gaussians(
            mu=torch.cat([xy, torch.zeros_like(xy[..., :1])], -1),
            scale=torch.cat([size, torch.full_like(size[..., :1], FLOOR_THICKNESS)], -1),
            quat=xy.new_tensor(IDENTITY_QUAT).expand(*xy.shape[:2], 4),
            opacity=torch.sigmoid(opacity[..., 0]),
            rgb=shift_colour(mean[:, None], rgb),
            sh1=sh1.unflatten(-1, (3, 3)),
        )
