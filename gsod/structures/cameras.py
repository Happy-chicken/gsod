"""Pinhole cameras: the views a batch is splatted into, or one view (view 0 in the scene frame). OpenCV axes,
cam2world 4x4; K 3x3 in pixels of the (resized) images, pixel centres at integers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Cameras:
    """cam2world (..., 4, 4), K (..., 3, 3) in pixels of the (H, W) images, the near plane; leading dims (B, V) for
    a batch's views, (B,) for one view per scene."""

    cam2world: torch.Tensor
    intrinsics: torch.Tensor
    image_size: tuple[int, int]
    near: float

    @property
    def origin(self) -> torch.Tensor:
        """-> camera centres (..., 3)."""
        return self.cam2world[..., :3, 3]

    @property
    def rot(self) -> torch.Tensor:
        """-> camera-to-world rotations (..., 3, 3)."""
        return self.cam2world[..., :3, :3]

    def view(self, i: int) -> Cameras:
        """(B, V) views -> view i (B,)."""
        return replace(self, cam2world=self.cam2world[..., i, :, :], intrinsics=self.intrinsics[..., i, :, :])

    def first(self, n: int) -> Cameras:
        """(B, V) views -> the first n (B, n)."""
        return replace(self, cam2world=self.cam2world[..., :n, :, :], intrinsics=self.intrinsics[..., :n, :, :])

    def rays(self, uv: torch.Tensor) -> torch.Tensor:
        """Pixels (..., N, 2) -> ray directions (..., N, 3) through them, not normalised; one view per scene."""
        uv1 = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
        return uv1 @ torch.linalg.inv(self.intrinsics).to(uv.dtype).mT @ self.rot.mT

    def grid_rays(self, side: int) -> torch.Tensor:
        """-> unit rays through the centres of a side x side grid over the image (..., side^2, 3)."""
        h, w = self.image_size
        idx = torch.arange(side, device=self.cam2world.device, dtype=self.cam2world.dtype) + 0.5
        vv, uu = torch.meshgrid(idx * h / side - 0.5, idx * w / side - 0.5, indexing="ij")
        return F.normalize(self.rays(torch.stack([uu, vv], -1).reshape(-1, 2)), dim=-1)

    def to_camera(self, points: torch.Tensor) -> torch.Tensor:
        """Points (..., N, 3) -> the camera's frame (..., N, 3); one view per scene."""
        return (points - self.origin[..., None, :]) @ self.rot

    def pixels(self, points: torch.Tensor) -> torch.Tensor:
        """Points (..., N, 3) -> pixels (..., N, 2); one view per scene."""
        p = self.to_camera(points) @ self.intrinsics.to(points.dtype).mT
        return p[..., :2] / p[..., 2:].clamp_min(1e-4)

    def pixel_size(self, points: torch.Tensor) -> torch.Tensor:
        """Points (..., N, 3) -> one pixel at their depth (..., N), in their units; no gradient; one view per scene."""
        depth = self.to_camera(points.detach())[..., 2].clamp_min(1e-4)
        k = self.intrinsics
        return depth / (k[..., 0, 0] * k[..., 1, 1]).sqrt()[..., None]
