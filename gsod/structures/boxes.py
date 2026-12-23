"""Each object slot's box on the floor, any leading dims (e.g. (B, K)); scene frame."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gsod.structures.frame import FLOOR_THICKNESS, SceneFrame


@dataclass
class ObjectBox:
    """Anchor (..., 2) on the floor, half sizes extent (..., 3); the box spans x, y: anchor +- (ex, ey),
    z: [0, 2 ez]."""

    anchor: torch.Tensor
    extent: torch.Tensor

    def corners(self) -> torch.Tensor:
        """-> 8 corners (..., 8, 3); 0-3 bottom, 4-7 top, both counter-clockwise."""
        sx = self.anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
        sy = self.anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
        top = self.anchor.new_tensor([0.0] * 4 + [1.0] * 4)
        x = self.anchor[..., None, 0] + sx * self.extent[..., None, 0]
        y = self.anchor[..., None, 1] + sy * self.extent[..., None, 1]
        z = 2.0 * top * self.extent[..., None, 2]
        return torch.stack([x, y, z], -1)

    def point_at(self, t: torch.Tensor) -> torch.Tensor:
        """Box coordinates (..., N, 3) in [-1, 1]^3 -> points (..., N, 3); heights kept above the background."""
        xy = self.anchor[..., None, :] + self.extent[..., None, :2] * t[..., :2]
        hi = (2.0 * self.extent[..., 2])[..., None, None]
        return torch.cat([xy, FLOOR_THICKNESS + (hi - FLOOR_THICKNESS) * 0.5 * (t[..., 2:] + 1.0)], -1)

    def coords(self, points: torch.Tensor) -> torch.Tensor:
        """Points (..., N, 3) -> their box coordinates (..., N, 3): point_at's inverse; past [-1, 1]: outside."""
        origin = torch.cat([self.anchor, torch.full_like(self.anchor[..., :1], FLOOR_THICKNESS)], -1)
        t = (points - origin[..., None, :]) / self.half_spans()[..., None, :]
        return torch.cat([t[..., :2], t[..., 2:] - 1.0], -1)

    def world_corners(self, frame: SceneFrame) -> torch.Tensor:
        """Boxes (B, K) -> their corners in the world (B, K, 8, 3)."""
        return frame.to_world(self.corners())

    def half_spans(self) -> torch.Tensor:
        """-> points per unit of box coordinate along x, y, z (..., 3): point_at's slope."""
        return torch.cat([self.extent[..., :2], self.extent[..., 2:] - 0.5 * FLOOR_THICKNESS], -1)
