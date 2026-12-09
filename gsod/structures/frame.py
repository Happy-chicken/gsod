"""View 0's scene frame: world turned so view 0 looks along +x, centred where its optical axis meets the
floor, scaled by 1 / R (R: radius of the largest floor disc view 0 sees about that point)."""

from __future__ import annotations

from typing import Annotated as Shaped
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from gsod.utils.geometry import camera_directions, project, yaw_matrix

_BORDER_SAMPLES = 64  # image-border points cast onto the floor for R


class SceneFrame(NamedTuple):
    """yaw, centre c, scale R in the world; origin, rot: view 0's camera in the frame; intrinsics: its K.
    One frame per scene (leading dims "...", usually B)."""

    yaw: Shaped[Tensor, "..."]
    centre: Shaped[Tensor, "... 3"]
    scale: Shaped[Tensor, "..."]
    origin: Shaped[Tensor, "... 3"]
    rot: Shaped[Tensor, "... 3 3"]
    intrinsics: Shaped[Tensor, "... 3 3"]

    @classmethod
    def from_view0(
        cls, cam2world: Shaped[Tensor, "... 4 4"], intrinsics: Shaped[Tensor, "... 3 3"], image_size: tuple[int, int]
    ) -> SceneFrame:
        """View 0's cam2world and K -> its SceneFrame."""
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

    def grid_rays(self, side: int, image_size: tuple[int, int]) -> Shaped[Tensor, "B side*side 3"]:
        """-> unit view-0 rays through the centres of a side x side grid over the image, scene frame."""
        h, w = image_size
        idx = torch.arange(side, device=self.rot.device, dtype=self.rot.dtype) + 0.5
        vv, uu = torch.meshgrid(idx * h / side - 0.5, idx * w / side - 0.5, indexing="ij")
        rays = camera_directions(torch.stack([uu, vv], -1).reshape(-1, 2), self.intrinsics) @ self.rot.mT
        return F.normalize(rays, dim=-1)

    def to_camera(self, points: Shaped[Tensor, "B N 3"]) -> Shaped[Tensor, "B N 3"]:
        """Scene-frame points -> view 0's camera frame."""
        return (points - self.origin[:, None]) @ self.rot

    def pixels(self, points: Shaped[Tensor, "B N 3"]) -> Shaped[Tensor, "B N 2"]:
        """Scene-frame points -> view-0 pixels."""
        return project(self.to_camera(points), self.intrinsics)

    def pixel_size(self, points: Shaped[Tensor, "B N 3"]) -> Shaped[Tensor, "B N"]:
        """Scene-frame points -> one view-0 pixel at their depth, scene units; no gradient."""
        depth = self.to_camera(points.detach())[..., 2].clamp_min(1e-4)
        k = self.intrinsics
        return depth / (k[:, 0, 0] * k[:, 1, 1]).sqrt()[:, None]

    def points_to_world(self, points: Shaped[Tensor, "B ... 3"]) -> Shaped[Tensor, "B ... 3"]:
        """Scene-frame points -> world: turned by the frame's yaw, then placed."""
        flat = points.flatten(1, -2) @ yaw_matrix(self.yaw).to(points.dtype).mT  # (B, M, 3)
        return self.aligned_to_world(flat.view(points.shape))

    def aligned_to_world(self, points: Shaped[Tensor, "B ... 3"]) -> Shaped[Tensor, "B ... 3"]:
        """World-aligned scene-frame points (the floor's) -> world: scaled and moved, not turned."""
        flat = points.flatten(1, -2)  # (B, M, 3)
        flat = flat * self.scale.to(points.dtype)[..., None, None] + self.centre.to(points.dtype)[..., None, :]
        return flat.view(points.shape)
