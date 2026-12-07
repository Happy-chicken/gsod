"""Pixel encoder: conv U-Net over view 0 for the refine reads and the splatter (positions are embedded there)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.layers import conv_block

WIDTHS = (64, 128, 256, 256)  # channels at 1, 1/2, 1/4, 1/8


class UNetEncoder(nn.Module):
    """Bx3xHxW image -> BxCxHxW feature map (C = z_dim)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.down = nn.ModuleList()
        c_in = 3
        for i, c in enumerate(WIDTHS):  # level 0 full size, each next one stride 2
            self.down.append(nn.Sequential(conv_block(c_in, c, stride=1 if i == 0 else 2), conv_block(c, c)))
            c_in = c
        self.up = nn.ModuleList()
        for skip in reversed(WIDTHS[:-1]):  # upsample, concat the skip, two convs
            self.up.append(nn.Sequential(conv_block(c_in + skip, skip), conv_block(skip, skip)))
            c_in = skip
        self.to_out = nn.Conv2d(c_in, z_dim, 1)
        self.norm = nn.LayerNorm(z_dim)  # per pixel: bounded features (unbounded ones blew the refine head up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return self.norm(self.to_out(x).movedim(1, -1)).movedim(-1, 1)
