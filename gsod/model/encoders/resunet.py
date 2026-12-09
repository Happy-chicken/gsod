"""Pixel encoder for the lifter: SlotLifter's (IBRNet's) ResUNet, ResNet34 cut after layer3, two up-steps."""

from __future__ import annotations

from typing import Annotated as Shaped

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ResNet34's first three stages: widths and BasicBlocks; the stem's width.
WIDTHS, BLOCKS, STEM = (64, 128, 256), (3, 4, 6), 64


def _norm(c: int) -> nn.Module:
    return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)


class BasicBlock(nn.Module):
    """ResNet's two 3x3 convs with a skip (1x1 conv when the shape changes)."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False, padding_mode="reflect"),
            _norm(c_out),
            nn.ReLU(True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False, padding_mode="reflect"),
            _norm(c_out),
        )
        self.skip = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), _norm(c_out))

    def forward(self, x: Shaped[Tensor, "B C H W"]) -> Shaped[Tensor, "B C' H' W'"]:
        return F.relu(self.body(x) + self.skip(x))


def _stage(c_in: int, c_out: int, blocks: int) -> nn.Sequential:
    return nn.Sequential(BasicBlock(c_in, c_out, 2), *(BasicBlock(c_out, c_out, 1) for _ in range(blocks - 1)))


def _conv(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, 1, 1, padding_mode="reflect"), _norm(c_out), nn.ELU(True))


class ResUNetEncoder(nn.Module):
    """Image -> features at H/4 (C = z_dim), each pixel layer-normed."""

    def __init__(self, z_dim: int):
        super().__init__()
        w1, w2, w3 = WIDTHS
        stem = nn.Conv2d(3, STEM, 7, 2, 3, bias=False, padding_mode="reflect")
        self.stem = nn.Sequential(stem, _norm(STEM), nn.ReLU(True))
        self.layer1, self.layer2 = _stage(STEM, w1, BLOCKS[0]), _stage(w1, w2, BLOCKS[1])
        self.layer3 = _stage(w2, w3, BLOCKS[2])
        self.up3, self.fuse3 = _conv(w3, w2), _conv(2 * w2, w2)
        self.up2, self.fuse2 = _conv(w2, w1), _conv(2 * w1, w1)
        self.out = nn.Conv2d(w1, z_dim, 1)
        self.norm = nn.LayerNorm(z_dim)  # bounded features (an unbounded linear output overflowed the scales)

    def forward(self, x: Shaped[Tensor, "B 3 H W"]) -> Shaped[Tensor, "B C H/4 W/4"]:
        x1 = self.layer1(self.stem(x))  # /4
        x2 = self.layer2(x1)  # /8
        x3 = self.layer3(x2)  # /16
        y = self.fuse3(torch.cat([self.up3(_up(x3)), x2], 1))
        y = self.fuse2(torch.cat([self.up2(_up(y)), x1], 1))
        return self.norm(self.out(y).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _up(x: Shaped[Tensor, "B C H W"]) -> Shaped[Tensor, "B C 2H 2W"]:
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
