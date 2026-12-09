"""Each object slot's box on the floor, slots flattened (B*K, ...); scene frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated as Shaped

import torch
from torch import Tensor

FLOOR_THICKNESS = 0.005  # the floor Gaussians' thickness; boxes start on top of it


@dataclass
class ObjectBox:
    """anchor_init on the floor, anchor, half sizes extent, the slot's colour and presence; shape (B, K).
    The box spans x, y: anchor +- (ex, ey), z: [0, 2 ez]."""

    anchor_init: Shaped[Tensor, "BK 3"]
    anchor: Shaped[Tensor, "BK 2"]
    extent: Shaped[Tensor, "BK 3"]
    colour: Shaped[Tensor, "BK 3"]
    presence: Shaped[Tensor, "BK"]
    shape: tuple[int, int]

    def per_scene(self, x: Shaped[Tensor, "BK ..."]) -> Shaped[Tensor, "B K ..."]:
        return x.unflatten(0, self.shape)

    def corners(self) -> Shaped[Tensor, "BK 8 3"]:
        """-> 8 corners; 0-3 bottom, 4-7 top, both counter-clockwise."""
        sx = self.anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
        sy = self.anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
        top = self.anchor.new_tensor([0.0] * 4 + [1.0] * 4)
        x = self.anchor[..., None, 0] + sx * self.extent[..., None, 0]
        y = self.anchor[..., None, 1] + sy * self.extent[..., None, 1]
        z = 2.0 * top * self.extent[..., None, 2]
        return torch.stack([x, y, z], -1)

    def point_at(self, t: Shaped[Tensor, "BK N 3"]) -> Shaped[Tensor, "BK N 3"]:
        """Box coordinates in [-1, 1]^3 -> points; heights kept above the floor's Gaussians."""
        xy = self.anchor[:, None] + self.extent[:, None, :2] * t[..., :2]
        hi = (2.0 * self.extent[:, 2])[:, None, None]
        return torch.cat([xy, FLOOR_THICKNESS + (hi - FLOOR_THICKNESS) * 0.5 * (t[..., 2:] + 1.0)], -1)

    def half_spans(self) -> Shaped[Tensor, "BK 3"]:
        """-> points per unit of box coordinate along x, y, z: point_at's slope."""
        return torch.cat([self.extent[:, :2], self.extent[:, 2:] - 0.5 * FLOOR_THICKNESS], -1)
