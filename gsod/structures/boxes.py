"""Each object slot's box on the floor, slots flattened (B*K, ...); scene frame."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ObjectBox:
    """anchor_init (B*K, 3) on the floor, anchor (B*K, 2), half sizes extent (B*K, 3), the slot's
    colour (B*K, 3) and presence (B*K,); shape (B, K)."""

    anchor_init: torch.Tensor
    anchor: torch.Tensor
    extent: torch.Tensor
    colour: torch.Tensor
    presence: torch.Tensor
    shape: tuple[int, int]

    def per_scene(self, x: torch.Tensor) -> torch.Tensor:
        """(B*K, ...) -> (B, K, ...)."""
        return x.unflatten(0, self.shape)
