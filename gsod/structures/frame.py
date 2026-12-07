"""View 0's scene frame: world turned so view 0 looks along +x, centred where its optical axis meets the
floor, scaled by 1 / R (R: radius of the largest floor disc view 0 sees about that point)."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from gsod.utils.geometry import camera_directions, project, yaw_matrix

_BORDER_SAMPLES = 64  # image-border points cast onto the floor for R


class SceneFrame(NamedTuple):
    """yaw, centre c, scale R in the world; origin, rot: view 0's camera in
    the frame; intrinsics: its K. Fields may have a leading batch dim (one frame per scene)."""

    yaw: torch.Tensor
    centre: torch.Tensor
    scale: torch.Tensor
    origin: torch.Tensor
    rot: torch.Tensor
    intrinsics: torch.Tensor

    @classmethod
    def from_view0(cls, cam2world: torch.Tensor, intrinsics: torch.Tensor, image_size: tuple[int, int]) -> SceneFrame:
        """View 0's cam2world (..., 4, 4) and K (..., 3, 3) -> its SceneFrame."""
        rot, o = cam2world[..., :3, :3], cam2world[..., :3, 3]
        forward = rot[..., 2]
        yaw = torch.atan2(forward[..., 1], forward[..., 0])
        centre = o - (o[..., 2:] / forward[..., 2:]) * forward
        # R: nearest image-border point cast onto the floor.
        h, w = image_size
        s = torch.linspace(0.0, 1.0, _BORDER_SAMPLES, device=o.device, dtype=o.dtype)
        zero, one = torch.zeros_like(s), torch.ones_like(s)
        u = torch.cat([s, s, zero, one]) * (w - 1)
        v = torch.cat([zero, one, s, s]) * (h - 1)
        d = camera_directions(torch.stack([u, v], -1), intrinsics) @ rot.mT
        down = d[..., 2] < -1e-6
        t = -o[..., 2:] / torch.where(down, d[..., 2], -torch.ones_like(u))
        reach = (o[..., None, :2] + t[..., None] * d[..., :2] - centre[..., None, :2]).norm(dim=-1)
        scale = torch.where(down, reach, torch.full_like(reach, float("inf"))).amin(-1)
        to_frame = yaw_matrix(-yaw).to(o.dtype)
        origin = (to_frame @ (o - centre)[..., None])[..., 0] / scale[..., None]
        return cls(yaw, centre, scale, origin, to_frame @ rot, intrinsics.to(o.dtype))

    def grid_rays(self, side: int, image_size: tuple[int, int]) -> torch.Tensor:
        """-> unit view-0 rays through the centres of a side x side grid over the image (B, side^2, 3), scene frame."""
        h, w = image_size
        idx = torch.arange(side, device=self.rot.device, dtype=self.rot.dtype) + 0.5
        vv, uu = torch.meshgrid(idx * h / side - 0.5, idx * w / side - 0.5, indexing="ij")
        rays = camera_directions(torch.stack([uu, vv], -1).reshape(-1, 2), self.intrinsics) @ self.rot.mT
        return F.normalize(rays, dim=-1)

    def pixel_rays(self, image_size: tuple[int, int]) -> torch.Tensor:
        """-> view-0 rays through every pixel centre (B, H*W, 3), camera frame, z = 1."""
        h, w = image_size
        vv, uu = torch.meshgrid(
            torch.arange(h, device=self.rot.device, dtype=self.rot.dtype),
            torch.arange(w, device=self.rot.device, dtype=self.rot.dtype),
            indexing="ij",
        )
        return camera_directions(torch.stack([uu, vv], -1).reshape(-1, 2), self.intrinsics)

    def to_camera(self, points: torch.Tensor) -> torch.Tensor:
        """Scene-frame points (B, N, 3) -> view 0's camera frame (B, N, 3)."""
        return (points - self.origin[:, None]) @ self.rot

    def pixels(self, points: torch.Tensor) -> torch.Tensor:
        """Scene-frame points (B, N, 3) -> view-0 pixels (B, N, 2)."""
        return project(self.to_camera(points), self.intrinsics)

    def pixel_size(self, points: torch.Tensor) -> torch.Tensor:
        """Scene-frame points (B, N, 3) -> one view-0 pixel at their depth (B, N), scene units; no gradient."""
        depth = self.to_camera(points.detach())[..., 2].clamp_min(1e-4)
        k = self.intrinsics
        return depth / (k[:, 0, 0] * k[:, 1, 1]).sqrt()[:, None]

    def points_to_world(self, points: torch.Tensor, rotate: bool = True) -> torch.Tensor:
        """Scene-frame points (B, ..., 3) -> world; rotate=False for world-aligned ones (the floor)."""
        flat = points.flatten(1, -2)  # (B, M, 3)
        if rotate:
            flat = flat @ yaw_matrix(self.yaw).to(points.dtype).mT
        flat = flat * self.scale.to(points.dtype)[..., None, None] + self.centre.to(points.dtype)[..., None, :]
        return flat.view(points.shape)
