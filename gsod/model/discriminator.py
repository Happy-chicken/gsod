"""A conditional residual discriminator on one random PATCH x PATCH crop per image: an image and the
blurred truth of its view -> one logit, real and true to that view. Equalised learning rate,
average-pool downsampling, residual blocks, minibatch stddev."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

PATCH = 64  # each image judged on one random PATCH x PATCH crop
BLUR = 8  # the truth is shown averaged over BLUR x BLUR pixels: what is where, no detail
WIDTHS = {64: 32, 32: 64, 16: 64, 8: 128, 4: 128}  # feature side -> channels
GAIN = 1.4  # gain after each block (about sqrt(2))
LEAKY_SLOPE = 0.2
STDDEV_GROUP = 4  # images per minibatch-stddev group


class EqualConv2d(nn.Module):
    """Conv, no bias, weights N(0, 1) scaled by 1 / sqrt(fan in) at run time (equalised learning rate)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, padding: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(c_out, c_in, kernel, kernel))
        self.scale, self.padding = 1 / math.sqrt(c_in * kernel**2), padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.scale, padding=self.padding)


class EqualLinear(nn.Module):
    """Linear with an equalised learning rate."""

    def __init__(self, d_in: int, d_out: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        self.scale = 1 / math.sqrt(d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


class ConvLayer(nn.Sequential):
    """[2x2 average pool,] conv [, leaky ReLU]; padding 1 by default (the 1x1 first layer's too)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, down: bool = False, act: bool = True, padding: int = 1):
        layers: list[nn.Module] = [nn.AvgPool2d(2)] if down else []
        layers.append(EqualConv2d(c_in, c_out, kernel, padding))
        if act:
            layers.append(nn.LeakyReLU(LEAKY_SLOPE))
        super().__init__(*layers)


class ResBlock(nn.Module):
    """Two 3x3 convs, the second halving the side, plus a 1x1 skip; each scaled by GAIN, summed / sqrt(2)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = ConvLayer(c_in, c_in, 3)
        self.conv2 = ConvLayer(c_in, c_out, 3, down=True)
        self.skip = ConvLayer(c_in, c_out, 1, down=True, act=False, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x) * GAIN) * GAIN
        return (out + self.skip(x) * GAIN) / math.sqrt(2)


def random_patches(images: torch.Tensor) -> torch.Tensor:
    """Images (N, C, H, W), H, W >= PATCH -> one random PATCH x PATCH crop of each (N, C, PATCH, PATCH)."""
    n, _, h, w = images.shape
    y = torch.randint(0, h - PATCH + 1, (n, 1, 1), device=images.device)
    x = torch.randint(0, w - PATCH + 1, (n, 1, 1), device=images.device)
    side = torch.arange(PATCH, device=images.device)
    scene = torch.arange(n, device=images.device)[:, None, None]
    return images.permute(0, 2, 3, 1)[scene, y + side[:, None], x + side].permute(0, 3, 1, 2)


def blurred(images: torch.Tensor) -> torch.Tensor:
    """Images (N, C, H, W) -> the same without their detail: BLUR x BLUR means, interpolated back."""
    return F.interpolate(F.avg_pool2d(images, BLUR), scale_factor=BLUR, mode="bilinear", align_corners=False)


def minibatch_stddev(x: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) -> (N, C + 1, H, W): + the features' stddev across each group of images (variety)."""
    n, c, h, w = x.shape
    group = math.gcd(n, STDDEV_GROUP)
    std = (x.view(group, -1, c, h, w).var(0, unbiased=False) + 1e-8).sqrt()  # (N / group, C, H, W)
    std = std.mean((1, 2, 3))[:, None, None, None].repeat(group, 1, h, w)
    return torch.cat([x, std], 1)


class Discriminator(nn.Module):
    """Images and the true images of their views (N, 3, H, W) in [0, 1], H, W >= PATCH -> logits (N,), each
    from a random patch of the image and of its blurred truth, at the same place; real > 0.
    The padded 1x1 first conv makes the side PATCH + 2; the pools floor it back to 4."""

    def __init__(self):
        super().__init__()
        sides = [PATCH >> i for i in range(len(WIDTHS))]  # 64, 32, 16, 8, 4
        blocks = [ResBlock(WIDTHS[a], WIDTHS[b]) for a, b in zip(sides, sides[1:])]
        self.convs = nn.Sequential(ConvLayer(6, WIDTHS[PATCH], 1), *blocks)
        c = WIDTHS[sides[-1]]
        self.final_conv = ConvLayer(c + 1, c, 3)
        self.hidden = EqualLinear(c * sides[-1] ** 2, c, bias=False)
        self.out = EqualLinear(c, 1)

    def forward(self, images: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        pairs = random_patches(torch.cat([images, blurred(truth)], 1))
        x = self.convs(2.0 * pairs - 1.0) * GAIN
        x = self.final_conv(minibatch_stddev(x)) * GAIN
        x = F.leaky_relu(self.hidden(x.flatten(1)), LEAKY_SLOPE) * GAIN
        return self.out(x)[:, 0]
