"""Codebook: each object slot cut into NUM_BLOCKS blocks, each block replaced by the nearest code of its own codebook
(shared by all slots). The codes follow the blocks by moving averages; unused ones restart at a block."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NUM_BLOCKS, NUM_CODES = 8, 64  # blocks per slot; codes per block
DECAY = 0.99  # of the moving averages
DEAD = 0.01  # a code chosen fewer times per step than this (moving average) restarts
RESTART_COUNT = 1.0  # a restarted code's count: some 460 steps unused before it restarts again
EPS = 1e-6


class Codebook(nn.Module):
    """Object slots -> the same made of codes."""

    def __init__(self, dim: int):
        """dim: slot size."""
        super().__init__()
        self.on = True  # False (early in training): slots pass unquantised, the codes only follow them
        assert dim % NUM_BLOCKS == 0, "the slot size must be a multiple of NUM_BLOCKS"
        codes = torch.randn(NUM_BLOCKS, NUM_CODES, dim // NUM_BLOCKS)
        self.register_buffer("codes", codes)
        # Moving averages per step: times each code is chosen (0: all restart at the first step), sum of its blocks.
        self.register_buffer("counts", torch.zeros(NUM_BLOCKS, NUM_CODES))
        self.register_buffer("sums", torch.zeros_like(codes))

    def forward(self, slots: torch.Tensor, presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Object slots (B, K, C) and their presence (B, K) -> the slots made of codes (B, K, C), gradient straight
        through (not on: layer-normed only); the commitment: squared distance to their codes, present slots'."""
        # Layer-normed: slots cannot shrink to come nearer the codes.
        blocks = F.layer_norm(slots, slots.shape[-1:]).unflatten(-1, (NUM_BLOCKS, -1))  # (B, K, M, d)
        distance = (blocks.detach()[..., None, :] - self.codes).square().sum(-1)  # (B, K, M, NUM_CODES)
        index = distance.argmin(-1)
        chosen = self.codes[torch.arange(NUM_BLOCKS, device=index.device), index]  # (B, K, M, d)
        error = (blocks - chosen).square().mean((-2, -1))  # (B, K)
        commitment = (presence * error).sum() / presence.sum().clamp_min(EPS)
        if self.training:
            self._update(blocks.detach().flatten(0, 1), index.flatten(0, 1), presence.flatten())
        if self.on:
            blocks = blocks + (chosen - blocks).detach()
        return blocks.flatten(-2), commitment

    @torch.no_grad()
    def _update(self, blocks: torch.Tensor, index: torch.Tensor, weight: torch.Tensor) -> None:
        """Blocks (N, M, d), their codes (N, M), the slots' weights (N,) -> the codes moved to their blocks' mean,
        dead ones to a random block."""
        onehot = F.one_hot(index, NUM_CODES).to(blocks.dtype) * weight[:, None, None]  # (N, M, NUM_CODES)
        self.counts.lerp_(onehot.sum(0), 1 - DECAY)
        self.sums.lerp_(torch.einsum("nmk,nmd->mkd", onehot, blocks), 1 - DECAY)
        dead = self.counts < DEAD
        picks = torch.multinomial(weight + EPS, dead.numel(), replacement=True).view_as(dead)
        fresh = blocks[picks, torch.arange(NUM_BLOCKS, device=picks.device)[:, None]]  # (M, NUM_CODES, d)
        self.counts.masked_fill_(dead, RESTART_COUNT)
        self.sums.copy_(torch.where(dead[..., None], fresh * RESTART_COUNT, self.sums))
        self.codes.copy_(self.sums / self.counts[..., None])
