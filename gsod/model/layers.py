"""Small building blocks shared by the model."""

from __future__ import annotations

import math

import torch
from torch import nn

FFN_RATIO = 2  # TransformerLayer FFN width / d_model


def mlp(d_in: int, hidden: int, d_out: int, *, norm: bool = False, act=nn.ReLU) -> nn.Sequential:
    """Two linear layers with one activation: [LayerNorm,] Linear, act, Linear."""
    layers = [nn.LayerNorm(d_in)] if norm else []
    return nn.Sequential(*layers, nn.Linear(d_in, hidden), act(), nn.Linear(hidden, d_out))


@torch.no_grad()
def zero_(*layers: nn.Linear) -> None:
    """Weights and biases of layers to zero: their output starts at 0."""
    for layer in layers:
        layer.weight.zero_()
        layer.bias.zero_()


def conv_block(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    """3x3 conv (replicate padding), ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, padding_mode="replicate"), nn.ReLU(True))


def positional_encoding(x: torch.Tensor, bands: int) -> torch.Tensor:
    """x (..., 3) in [-1, 1] -> (..., 3 + 6 * bands): x, sin / cos(2^k pi x)."""
    freqs = math.pi * 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)
    angles = x[..., None] * freqs  # (..., 3, bands)
    return torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], -1)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def shift_colour(base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """A base colour in [0, 1] shifted by a residual in logit space."""
    return torch.sigmoid(torch.logit(base.clamp(0.02, 0.98)) + residual)


def attend(attn: nn.MultiheadAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention within each set: q (..., N, d), k, v (..., M, d), any leading dims -> (..., N, d)."""
    out = attn(q.flatten(0, -3), k.flatten(0, -3), v.flatten(0, -3), need_weights=False)[0]
    return out.unflatten(0, q.shape[:-2])


class TransformerLayer(nn.Module):
    """Self-attention among a set of tokens (pos, if given, added to queries and keys: DAB-DETR's
    positional queries), then an FFN; pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = mlp(d_model, FFN_RATIO * d_model, d_model, act=nn.GELU)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """x (..., N, d), pos (..., N, d) -> (..., N, d)."""
        h = self.norm_self(x)
        qk = h if pos is None else h + pos
        x = x + attend(self.self_attn, qk, qk, h)
        return x + self.mlp(self.norm_mlp(x))
