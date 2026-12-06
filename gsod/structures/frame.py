"""View 0's scene frame: world turned so view 0 looks along +x, centred where its optical axis meets the
floor, scaled by 1 / R (R: radius of the largest floor disc view 0 sees about that point). Moving points
and Gaussians from it to the world."""

from __future__ import annotations

from typing import NamedTuple

import torch

from gsod.utils.geometry import camera_directions, quat_mul

# The scene frame (view 0's).

_BORDER_SAMPLES = 64


class SceneFrame(NamedTuple):
    """yaw, centre c, scale R in the world; origin, rot: view 0's camera in
    the frame; intrinsics: its K. Fields may have a leading batch dim (one frame per scene)."""

    yaw: torch.Tensor
    centre: torch.Tensor
    scale: torch.Tensor
    origin: torch.Tensor
    rot: torch.Tensor
    intrinsics: torch.Tensor


def scene_frame(cam2world: torch.Tensor, intrinsics: torch.Tensor, image_size: tuple[int, int]) -> SceneFrame:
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
    return SceneFrame(yaw, centre, scale, origin, to_frame @ rot, intrinsics.to(o.dtype))


def pixel_size(points: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3) -> one view-0 pixel at their depth (B, N), scene units; no gradient."""
    depth = ((points.detach() - frame.origin[:, None]) @ frame.rot)[..., 2].clamp_min(1e-4)
    k = frame.intrinsics
    return depth / (k[:, 0, 0] * k[:, 1, 1]).sqrt()[:, None]


# Rotations about +z (the frame's yaw) of points, Gaussians and their SH.


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation by angle (...) about +z."""
    c, s = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        [torch.stack([c, -s, zero], -1), torch.stack([s, c, zero], -1), torch.stack([zero, zero, one], -1)], -2
    )


def yaw_quat(angle: torch.Tensor) -> torch.Tensor:
    """(..., 4) wxyz quaternion of the same rotation."""
    half = 0.5 * angle
    zero = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zero, zero, torch.sin(half)], -1)


def rotate_sh1(sh1: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Degree-1 SH (..., M, 3, 3) rotated by rot (..., 3, 3) (coefficients as
    w = (-c3, -c1, c2))."""
    c1, c2, c3 = sh1.unbind(-2)
    w = rot.to(sh1.dtype)[..., None, :, :] @ torch.stack([-c3, -c1, c2], -2)
    return torch.stack([-w[..., 1, :], w[..., 2, :], -w[..., 0, :]], -2)


# Scene frame -> world.


def points_to_world(points: torch.Tensor, frame: SceneFrame, rotate: bool = True) -> torch.Tensor:
    """Scene-frame points (B, ..., 3) -> world; rotate=False for world-aligned ones (the floor)."""
    flat = points.flatten(1, -2)  # (B, M, 3)
    if rotate:
        flat = flat @ yaw_matrix(frame.yaw).to(points.dtype).mT
    flat = flat * frame.scale.to(points.dtype)[..., None, None] + frame.centre.to(points.dtype)[..., None, :]
    return flat.view(points.shape)


def to_world(gaussians: dict[str, torch.Tensor], frame: SceneFrame, rotate: bool = True) -> dict[str, torch.Tensor]:
    """Gaussians (B, ..., per-Gaussian dims), scene frame -> world: positions moved, sizes scaled,
    orientations and SH turned by the frame's yaw (unless rotate=False)."""
    lead = gaussians["mu"].shape[1:-1]  # e.g. (M,) or (slots, G)
    out = {name: value.flatten(1, len(lead)) for name, value in gaussians.items()}  # (B, M, ...)
    if rotate:
        quat = yaw_quat(frame.yaw).to(out["quat"].dtype)[..., None, :].expand_as(out["quat"])
        out["quat"] = quat_mul(quat, out["quat"])
        if "sh1" in out:
            out["sh1"] = rotate_sh1(out["sh1"], yaw_matrix(frame.yaw))
    out["mu"] = points_to_world(out["mu"], frame, rotate)
    out["scale"] = out["scale"] * frame.scale.to(out["scale"].dtype)[..., None, None]
    return {name: value.unflatten(1, lead) for name, value in out.items()}
