"""A slot's box standing on the floor: the region its surface stays in."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch

# Vertices averaged for how far a mesh reaches toward its box's walls (a soft max).
FILL_TOP = 8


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

    def corners(self) -> torch.Tensor:
        """-> the 8 corners (..., 8, 3): 0-3 bottom, 4-7 top, both counter-clockwise."""
        sx = self.anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
        sy = self.anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
        top = self.anchor.new_tensor([0.0] * 4 + [1.0] * 4)
        x = self.anchor[..., None, 0] + sx * self.extent[..., None, 0]
        y = self.anchor[..., None, 1] + sy * self.extent[..., None, 1]
        return torch.stack([x, y, 2.0 * top * self.extent[..., None, 2]], -1)


def box_fill(c: torch.Tensor) -> torch.Tensor:
    """Box coordinates through tanh (..., V, 3) -> how far the mesh reaches toward the walls (..., 3): the mean
    of the FILL_TOP largest |x|, |y| and z (the top only: the bottom stands on the floor)."""
    side = torch.cat([c[..., :2].abs(), c[..., 2:]], -1)
    return side.topk(FILL_TOP, dim=-2).values.mean(-2)
