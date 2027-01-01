"""Codebook: each block of an object slot replaced by the nearest code of the block's own codebook (shared by all
slots). The codes follow the blocks by moving averages; unused ones restart at a block."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NUM_CODES = 64  # per block
DECAY = 0.99  # of the moving averages
DEAD = 0.01  # a code chosen fewer times per step than this (moving average) restarts
RESTART_COUNT = 1.0  # a restarted code's count: some 460 steps unused before it restarts again
EPS = 1e-6


class Codebook(nn.Module):
    """Object slots' blocks -> the same made of codes."""

    def __init__(self, num_blocks: int, dim: int):
        """num_blocks: per slot; dim: a block's size."""
        super().__init__()
        codes = torch.randn(num_blocks, NUM_CODES, dim)
        self.register_buffer("codes", codes)
        # Moving averages per step: times each code is chosen (0: all restart at the first step), sum of its blocks.
        self.register_buffer("counts", torch.zeros(num_blocks, NUM_CODES))
        self.register_buffer("sums", torch.zeros_like(codes))

    def forward(
        self, blocks: torch.Tensor, presence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Object slots' blocks (B, K, M, d) and presence (B, K) -> the blocks' codes (B, K, M, d), gradient straight
        through; which ones (B, K, M); the commitment: squared distance to them, present slots'."""
        distance = (blocks.detach()[..., None, :] - self.codes).square().sum(-1)  # (B, K, M, NUM_CODES)
        index = distance.argmin(-1)
        chosen = self.codes[torch.arange(index.shape[-1], device=index.device), index]  # (B, K, M, d)
        error = (blocks - chosen).square().mean((-2, -1))  # (B, K)
        commitment = (presence * error).sum() / presence.sum().clamp_min(EPS)
        if self.training:
            self._update(blocks.detach().flatten(0, 1), index.flatten(0, 1), presence.flatten())
        return blocks + (chosen - blocks).detach(), index, commitment

    @torch.no_grad()
    def _update(self, blocks: torch.Tensor, index: torch.Tensor, weight: torch.Tensor) -> None:
        """Blocks (N, M, d), their codes (N, M), the slots' weights (N,) -> the codes moved to their blocks' mean,
        dead ones to a random block."""
        onehot = F.one_hot(index, NUM_CODES).to(blocks.dtype) * weight[:, None, None]  # (N, M, NUM_CODES)
        self.counts.lerp_(onehot.sum(0), 1 - DECAY)
        self.sums.lerp_(torch.einsum("nmk,nmd->mkd", onehot, blocks), 1 - DECAY)
        dead = self.counts < DEAD
        picks = torch.multinomial(weight + EPS, dead.numel(), replacement=True).view_as(dead)
        fresh = blocks[picks, torch.arange(len(dead), device=picks.device)[:, None]]  # (M, NUM_CODES, d)
        self.counts.masked_fill_(dead, RESTART_COUNT)
        self.sums.copy_(torch.where(dead[..., None], fresh * RESTART_COUNT, self.sums))
        self.codes.copy_(self.sums / self.counts[..., None])
