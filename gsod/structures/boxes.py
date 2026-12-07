"""Each object slot's box on the floor, slots flattened (B*K, ...); scene frame."""

from __future__ import annotations

from dataclasses import dataclass

import torch

FLOOR_THICKNESS = 0.005  # the floor Gaussians' thickness; boxes start on top of it


@dataclass
class ObjectBox:
    """anchor_init (B*K, 3) on the floor, anchor (B*K, 2), half sizes extent (B*K, 3), the slot's
    colour (B*K, 3) and presence (B*K,); shape (B, K). The box spans x, y: anchor +- (ex, ey), z: [0, 2 ez]."""

    anchor_init: torch.Tensor
    anchor: torch.Tensor
    extent: torch.Tensor
    colour: torch.Tensor
    presence: torch.Tensor
    shape: tuple[int, int]

    def per_scene(self, x: torch.Tensor) -> torch.Tensor:
        """(B*K, ...) -> (B, K, ...)."""
        return x.unflatten(0, self.shape)

    def corners(self) -> torch.Tensor:
        """-> 8 corners (B*K, 8, 3); 0-3 bottom, 4-7 top, both counter-clockwise."""
        sx = self.anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
        sy = self.anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
        top = self.anchor.new_tensor([0.0] * 4 + [1.0] * 4)
        x = self.anchor[..., None, 0] + sx * self.extent[..., None, 0]
        y = self.anchor[..., None, 1] + sy * self.extent[..., None, 1]
        z = 2.0 * top * self.extent[..., None, 2]
        return torch.stack([x, y, z], -1)

    def point_at(self, t: torch.Tensor) -> torch.Tensor:
        """Box coordinates (B*K, N, 3) in [-1, 1]^3 -> points (B*K, N, 3); heights kept above the floor's Gaussians."""
        xy = self.anchor[:, None] + self.extent[:, None, :2] * t[..., :2]
        hi = (2.0 * self.extent[:, 2])[:, None, None]
        return torch.cat([xy, FLOOR_THICKNESS + (hi - FLOOR_THICKNESS) * 0.5 * (t[..., 2:] + 1.0)], -1)

    def coordinates(self, points: torch.Tensor) -> torch.Tensor:
        """Points (B*K, N, 3) -> their box coordinates (B*K, N, 3) (point_at's inverse)."""
        t_xy = (points[..., :2] - self.anchor[:, None]) / self.extent[:, None, :2]
        hi = (2.0 * self.extent[:, 2])[:, None, None]
        return torch.cat([t_xy, 2.0 * (points[..., 2:] - FLOOR_THICKNESS) / (hi - FLOOR_THICKNESS) - 1.0], -1)
