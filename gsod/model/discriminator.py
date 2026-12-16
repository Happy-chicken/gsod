"""Patch discriminator for the adversarial loss (uORF): an image -> a realism logit per patch."""

from __future__ import annotations

import torch
from torch import nn

CHANNELS = (64, 128, 128, 128)  # each conv halves the side: 128 -> 8 x 8 patches
KERNEL = 4
LEAKY_SLOPE = 0.2


class Discriminator(nn.Module):
    """Images (N, 3, H, W) in [0, 1] -> logits (N, 1, H / 16, W / 16); real > 0."""

    def __init__(self):
        super().__init__()
        layers, c_in = [], 3
        for c in CHANNELS:
            layers += [nn.Conv2d(c_in, c, KERNEL, stride=2, padding=1), nn.LeakyReLU(LEAKY_SLOPE)]
            c_in = c
        self.net = nn.Sequential(*layers, nn.Conv2d(c_in, 1, 3, padding=1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(2.0 * images - 1.0)
