"""View 0's scene frame (the world: +z up, the floor at z = 0): world turned so view 0 looks along +x, centred where
its optical axis meets the floor, scaled by 1 / R (R: radius of the largest floor disc view 0 sees about that
point)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from gsod.structures.cameras import Cameras
from gsod.utils.rotations import yaw_matrix

_BORDER_SAMPLES = 64  # image-border points cast onto the floor for R
FLOOR_HALF = 3.0  # the floor the background covers: [-FLOOR_HALF, FLOOR_HALF]^2, past view 0's camera
FLOOR_THICKNESS = 0.005  # the background Gaussians' thickness; boxes start on top of it


@dataclass(frozen=True)
class SceneFrame:
    """yaw, centre c, scale R in the world (B, ...); view 0's camera in the frame (B,)."""

    yaw: torch.Tensor
    centre: torch.Tensor
    scale: torch.Tensor
    view0: Cameras

    @classmethod
    def from_view0(cls, cams: Cameras) -> SceneFrame:
        """Cameras (B, V views) -> view 0's SceneFrame."""
        view0 = cams.view(0)
        o, forward = view0.origin, view0.rot[..., 2]
        yaw = torch.atan2(forward[..., 1], forward[..., 0])
        centre = o - (o[..., 2:] / forward[..., 2:]) * forward
        scale = _floor_radius(view0, centre)
        to_frame = yaw_matrix(-yaw).to(o.dtype)
        cam2frame = view0.cam2world.clone()
        cam2frame[..., :3, :3] = to_frame @ view0.rot
        cam2frame[..., :3, 3] = (to_frame @ (o - centre)[..., None])[..., 0] / scale[..., None]
        return cls(yaw, centre, scale, replace(view0, cam2world=cam2frame, intrinsics=view0.intrinsics.to(o.dtype)))

    def to_world(self, points: torch.Tensor) -> torch.Tensor:
        """Scene-frame points (B, ..., 3) -> world: rotated, then placed."""
        return self.place(self.rotate(points))

    def rotate(self, points: torch.Tensor) -> torch.Tensor:
        """Points (B, ..., 3) -> rotated by the frame's yaw about +z."""
        flat = points.flatten(1, -2) @ yaw_matrix(self.yaw).to(points.dtype).mT  # (B, M, 3)
        return flat.view(points.shape)

    def place(self, points: torch.Tensor) -> torch.Tensor:
        """Points (B, ..., 3) -> scaled by R, moved to the centre: to_world without the rotation (the background's)."""
        flat = points.flatten(1, -2)  # (B, M, 3)
        flat = flat * self.scale.to(points.dtype)[..., None, None] + self.centre.to(points.dtype)[..., None, :]
        return flat.view(points.shape)


def _floor_radius(view: Cameras, centre: torch.Tensor) -> torch.Tensor:
    """One world view per scene (B,), the floor point it looks at (B, 3) -> R (B,): the nearest image-border point
    cast onto the floor."""
    o = view.origin
    h, w = view.image_size
    s = torch.linspace(0.0, 1.0, _BORDER_SAMPLES, device=o.device, dtype=o.dtype)
    zero, one = torch.zeros_like(s), torch.ones_like(s)
    u = torch.cat([s, s, zero, one]) * (w - 1)
    v = torch.cat([zero, one, s, s]) * (h - 1)
    d = view.rays(torch.stack([u, v], -1))
    down = d[..., 2] < -1e-6
    t = -o[..., 2:] / torch.where(down, d[..., 2], -torch.ones_like(u))
    reach = (o[..., None, :2] + t[..., None] * d[..., :2] - centre[..., None, :2]).norm(dim=-1)
    return torch.where(down, reach, torch.full_like(reach, float("inf"))).amin(-1)
