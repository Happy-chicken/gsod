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


def conv_block(c_in: int, c_out: int, stride: int = 1, up: bool = False) -> nn.Sequential:
    """3x3 conv (replicate padding), ReLU [, 2x bilinear upsampling]."""
    layers = [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, padding_mode="replicate"), nn.ReLU(True)]
    if up:
        layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
    return nn.Sequential(*layers)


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
        """x (B, N, d), pos (B, N, d) -> (B, N, d)."""
        h = self.norm_self(x)
        qk = h if pos is None else h + pos
        x = x + self.self_attn(qk, qk, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


# ColourField: hidden layers (SlotLifter's colour MLP's), frequency bands of the points.
COLOUR_LAYERS, COLOUR_PE_BANDS = 4, 6


class ColourField(nn.Module):
    """Latents (N, C), points (N, G, 3) in [-1, 1], base colours (N, 3) -> per point the base shifted (N, G, 3) and
    SH1 (N, G, 3, 3): colour from the latent and the position alone, no pixel (SlotLifter's colour MLP)."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        # The first layer split in two: the latent's part once per latent, not once per point.
        self.latent_in = nn.Linear(z_dim, d)
        self.point_in = nn.Linear(3 + 6 * COLOUR_PE_BANDS, d, bias=False)
        hidden = [m for _ in range(COLOUR_LAYERS - 1) for m in (nn.Linear(d, d), nn.ReLU())]
        self.net = nn.Sequential(nn.ReLU(), *hidden, nn.Linear(d, 12))  # colour residual (3), SH1 (9)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].weight[3:].zero_()  # view-independent at first
            self.net[-1].bias.zero_()

    def forward(
        self, latent: torch.Tensor, points: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Points detached: the colour does not move them.
        pe = positional_encoding(points.detach(), COLOUR_PE_BANDS)
        raw = self.net(self.latent_in(latent)[:, None] + self.point_in(pe))
        return shift_colour(base[:, None], raw[..., :3]), raw[..., 3:].unflatten(-1, (3, 3))
