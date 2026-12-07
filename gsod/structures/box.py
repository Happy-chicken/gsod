"""A slot's box standing on the floor: the region its surface stays in."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class Box:
    """Per slot (..., ): anchor_init (3, the attention's point on the floor), anchor (2, on the floor), extent
    (3, half sizes); x, y: anchor +- (ex, ey), z: [0, 2 ez]. Scene frame."""

    anchor_init: torch.Tensor
    anchor: torch.Tensor
    extent: torch.Tensor

    def unflatten(self, shape: tuple[int, int]) -> Box:
        """(B*K, ...) -> (B, K, ...)."""
        return replace(self, **{f.name: getattr(self, f.name).unflatten(0, shape) for f in fields(self)})

    def position(self, p: torch.Tensor, floor: float) -> torch.Tensor:
        """Box coordinates before tanh (B*K, N, 3), the lowest height -> scene (B*K, N, 3), inside the box."""
        t = torch.tanh(p)  # position in the box, [-1, 1]^3
        xy = self.anchor[:, None] + self.extent[:, None, :2] * t[..., :2]
        hi = 2.0 * self.extent[:, None, 2:]
        return torch.cat([xy, floor + (hi - floor) * 0.5 * (t[..., 2:] + 1.0)], -1)
