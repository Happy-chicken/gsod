"""StyleGAN2's discriminator, as uORF uses it (at most MAX_CHANNELS wide, on PATCH x PATCH crops): an image ->
one realism logit. Equalised learning rate, blurred downsampling, residual blocks, minibatch stddev."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

PATCH = 64  # each image judged on one random PATCH x PATCH crop (uORF's fine stage)
MAX_CHANNELS = 128  # uORF's cap; StyleGAN2's widths are all above it up to 128 x 128
BLUR = (1.0, 3.0, 3.0, 1.0)  # the low-pass before each stride-2 conv
LEAKY_SLOPE = 0.2
STDDEV_GROUP = 4  # images per minibatch-stddev group
FINAL_SIDE = 4  # the blocks halve the side down to this


class EqualConv2d(nn.Module):
    """Conv with weights N(0, 1) scaled by 1 / sqrt(fan in) at run time (equalised learning rate)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, padding: int = 0, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(c_out, c_in, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(c_out)) if bias else None
        self.scale, self.stride, self.padding = 1 / math.sqrt(c_in * kernel**2), stride, padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.scale, self.bias, self.stride, self.padding)


class EqualLinear(nn.Module):
    """Linear with an equalised learning rate."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.scale = 1 / math.sqrt(d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


class ScaledLeakyReLU(nn.Module):
    """StyleGAN2's activation: leaky ReLU, gain sqrt(2)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x, LEAKY_SLOPE) * math.sqrt(2)


class Blur(nn.Module):
    """Depthwise BLUR x BLUR low-pass, padded by pad on each side."""

    def __init__(self, channels: int, pad: tuple[int, int]):
        super().__init__()
        k = torch.tensor(BLUR)
        k = k[:, None] * k[None, :]
        self.register_buffer("kernel", (k / k.sum()).expand(channels, 1, -1, -1).clone(), persistent=False)
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad[0], self.pad[1], self.pad[0], self.pad[1]))
        return F.conv2d(x, self.kernel, groups=x.shape[1])


class ConvLayer(nn.Sequential):
    """[Blur,] conv (stride 2 when downsampling: the side halves) [, leaky]."""

    def __init__(self, c_in: int, c_out: int, kernel: int, down: bool = False, act: bool = True):
        layers: list[nn.Module] = []
        if down:
            p = len(BLUR) - 2 + kernel - 1
            layers += [Blur(c_in, ((p + 1) // 2, p // 2)), EqualConv2d(c_in, c_out, kernel, stride=2, bias=act)]
        else:
            layers.append(EqualConv2d(c_in, c_out, kernel, padding=kernel // 2, bias=act))
        if act:
            layers.append(ScaledLeakyReLU())
        super().__init__(*layers)


class ResBlock(nn.Module):
    """Two 3x3 convs, the second halving the side, plus a 1x1 skip; summed / sqrt(2)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Sequential(ConvLayer(c_in, c_in, 3), ConvLayer(c_in, c_out, 3, down=True))
        self.skip = ConvLayer(c_in, c_out, 1, down=True, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.conv(x) + self.skip(x)) / math.sqrt(2)


def random_patches(images: torch.Tensor) -> torch.Tensor:
    """Images (N, C, H, W), H, W >= PATCH -> one random PATCH x PATCH crop of each (N, C, PATCH, PATCH)."""
    n, _, h, w = images.shape
    y = torch.randint(0, h - PATCH + 1, (n, 1, 1), device=images.device)
    x = torch.randint(0, w - PATCH + 1, (n, 1, 1), device=images.device)
    side = torch.arange(PATCH, device=images.device)
    scene = torch.arange(n, device=images.device)[:, None, None]
    return images.permute(0, 2, 3, 1)[scene, y + side[:, None], x + side].permute(0, 3, 1, 2)


def minibatch_stddev(x: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) -> (N, C + 1, H, W): + the features' stddev across each group of images (variety)."""
    n, c, h, w = x.shape
    group = math.gcd(n, STDDEV_GROUP)
    std = (x.view(group, -1, c, h, w).var(0, unbiased=False) + 1e-8).sqrt()  # (N / group, C, H, W)
    std = std.mean((1, 2, 3))[:, None, None, None].repeat(group, 1, h, w)
    return torch.cat([x, std], 1)


class Discriminator(nn.Module):
    """Images (N, 3, H, W) in [0, 1], H, W >= PATCH -> logits (N,), each from a random patch; real > 0."""

    def __init__(self):
        super().__init__()
        c = MAX_CHANNELS
        n_blocks = int(math.log2(PATCH // FINAL_SIDE))
        self.convs = nn.Sequential(ConvLayer(3, c, 1), *(ResBlock(c, c) for _ in range(n_blocks)))
        self.final_conv = ConvLayer(c + 1, c, 3)
        self.final = nn.Sequential(EqualLinear(c * FINAL_SIDE**2, c), ScaledLeakyReLU(), EqualLinear(c, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.final_conv(minibatch_stddev(self.convs(2.0 * random_patches(images) - 1.0)))
        return self.final(x.flatten(1))[:, 0]
