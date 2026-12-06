"""Small building blocks shared by the model."""

from __future__ import annotations

import math

import torch
from torch import nn


def mlp(d_in: int, hidden: int, d_out: int, *, norm: bool = False, act=nn.ReLU) -> nn.Sequential:
    """Two linear layers with one activation: [LayerNorm,] Linear, act, Linear."""
    layers = [nn.LayerNorm(d_in)] if norm else []
    return nn.Sequential(*layers, nn.Linear(d_in, hidden), act(), nn.Linear(hidden, d_out))


def conv_block(c_in: int, c_out: int, stride: int = 1, up: bool = False) -> nn.Sequential:
    """3x3 conv (replicate padding), ReLU [, 2x bilinear upsampling]."""
    layers = [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, padding_mode="replicate"), nn.ReLU(True)]
    if up:
        layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
    return nn.Sequential(*layers)


def positional_encoding(x: torch.Tensor, bands: int) -> torch.Tensor:
    """x (N, 3) in [-1, 1] -> (N, 3 + 6 * bands): x, sin / cos(2^k pi x)."""
    freqs = math.pi * 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)
    angles = x[..., None] * freqs  # (N, 3, bands)
    return torch.cat([x, angles.sin().flatten(1), angles.cos().flatten(1)], -1)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


# Colours kept this far from 0 and 1 before their logit.
COLOUR_MARGIN = 0.02


def colour_logit(colour: torch.Tensor) -> torch.Tensor:
    """A colour in [0, 1] -> its logit, finite."""
    return torch.logit(colour.clamp(COLOUR_MARGIN, 1.0 - COLOUR_MARGIN))


def shift_colour(base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """A base colour in [0, 1] shifted by a residual in logit space."""
    return torch.sigmoid(colour_logit(base) + residual)


def zero_last(net: nn.Sequential) -> nn.Sequential:
    """net, its last layer zero: its output 0 at first."""
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.zero_()
    return net


class TransformerLayer(nn.Module):
    """Self-attention among a slot's tokens (pos, if given, added to its queries and keys: DAB-DETR's
    positional queries), FFN; pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """x (K, P, d), pos (K, P, d) -> (K, P, d)."""
        h = self.norm_self(x)
        qk = h if pos is None else h + pos
        x = x + self.self_attn(qk, qk, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))
