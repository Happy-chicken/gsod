"""PixelLifter: the refine layers' read of view 0, cross-attention from each Gaussian to view 0's tokens (pixel
features and rgb, pooled to TOKEN_SIDE^2), biased by log ownership: each Gaussian knows its slot, so it reads
only its slot's pixels. No projection: PETR-style ray embeddings (a token's view-0 ray, a Gaussian's direction
from view 0's camera, one shared embedding) let the attention find a Gaussian's pixels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.layers import mlp
from gsod.structures import Gaussians, View0

TOKEN_SIDE = 32  # view 0 read as TOKEN_SIDE x TOKEN_SIDE tokens
OWNERSHIP_EPS = 1e-6  # floor of the ownership under the log bias


class PixelLifter(nn.Module):
    """q -> what each Gaussian reads of its own slot in view 0 (to add to q)."""

    def __init__(self, z_dim: int, d: int, n_heads: int, image_size: tuple[int, int]):
        super().__init__()
        self.n_heads, self.image_size = n_heads, tuple(image_size)
        self.norm_q = nn.LayerNorm(d)
        self.to_q = nn.Linear(d, d)
        self.to_kv = nn.Linear(z_dim + 3, 2 * d)  # token: pixel features, rgb
        self.ray_embed = mlp(3, d, d)  # unit direction from view 0's camera, scene frame; queries and keys
        self.out = nn.Linear(d, d)  # zero at first: the refine starts from the sketch
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, q: torch.Tensor, gaussians: Gaussians, view: View0) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians it reads at (B, K, G, ...), view 0 -> (B*K, G, d)."""
        b, k = gaussians.mu.shape[:2]
        tokens = F.adaptive_avg_pool2d(torch.cat([view.features, view.image], 1), TOKEN_SIDE)
        key, value = self.to_kv(tokens.flatten(2).transpose(1, 2)).chunk(2, -1)  # (B, T, d)
        key = key + self.ray_embed(view.frame.grid_rays(TOKEN_SIDE, self.image_size))
        key, value = (x.repeat_interleave(k, 0) for x in (key, value))  # (B*K, T, d): each slot its own row
        origin = view.frame.origin.repeat_interleave(k, 0)[:, None]
        direction = F.normalize(gaussians.mu.detach().flatten(0, 1) - origin, dim=-1)  # no gradient to them
        query = self.to_q(self.norm_q(q)) + self.ray_embed(direction)
        own = F.adaptive_avg_pool2d(view.attn, TOKEN_SIDE).flatten(0, 1).flatten(1)  # (B*K, T)
        bias = own.clamp_min(OWNERSHIP_EPS).log().to(query.dtype)[:, None, None]  # (B*K, 1, 1, T), every head and query

        def heads(x: torch.Tensor) -> torch.Tensor:  # (B*K, N, d) -> (B*K, h, N, d / h)
            return x.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)

        read = F.scaled_dot_product_attention(heads(query), heads(key), heads(value), attn_mask=bias)
        return self.out(read.transpose(1, 2).flatten(2))
