"""Geometry tools: pinhole cameras, rotations (matrices, quaternions, degree-1 SH), sphere directions.

World: +z up, floor at z = 0; cameras OpenCV, cam2world 4x4; intrinsics K
3x3 in pixels of the (resized) image, pixel centres at integers.
"""

from __future__ import annotations

import math
from typing import Annotated as Shaped

import torch
from torch import Tensor

# Cameras: K, pixels <-> rays.


def default_intrinsics(size: tuple[int, int], focal_ratio) -> Shaped[Tensor, "3 3"]:
    """Image (H, W), focal ratio (fx / W, fy / H) -> K, principal point at the centre."""
    h, w = size
    return torch.tensor(
        [[focal_ratio[0] * w, 0.0, (w - 1) / 2], [0.0, focal_ratio[1] * h, (h - 1) / 2], [0.0, 0.0, 1.0]]
    )


def camera_directions(
    uv: Shaped[Tensor, "... N 2"], intrinsics: Shaped[Tensor, "... 3 3"]
) -> Shaped[Tensor, "... N 3"]:
    """Pixels, K -> camera-frame ray directions, z = 1."""
    uv1 = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
    return uv1 @ torch.linalg.inv(intrinsics).to(uv.dtype).mT


def project(points: Shaped[Tensor, "... N 3"], intrinsics: Shaped[Tensor, "... 3 3"]) -> Shaped[Tensor, "... N 2"]:
    """Camera-frame points, K -> pixels."""
    p = points @ intrinsics.to(points.dtype).mT
    return p[..., :2] / p[..., 2:].clamp_min(1e-4)


# Rotations: about +z (yaw), quaternions, degree-1 SH; directions on the sphere.


def yaw_matrix(angle: Shaped[Tensor, "..."]) -> Shaped[Tensor, "... 3 3"]:
    """Rotation by angle about +z."""
    c, s = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        [torch.stack([c, -s, zero], -1), torch.stack([s, c, zero], -1), torch.stack([zero, zero, one], -1)], -2
    )


def yaw_quat(angle: Shaped[Tensor, "..."]) -> Shaped[Tensor, "... 4"]:
    """wxyz quaternion of the same rotation."""
    half = 0.5 * angle
    zero = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zero, zero, torch.sin(half)], -1)


def quat_mul(a: Shaped[Tensor, "... 4"], b: Shaped[Tensor, "... 4"]) -> Shaped[Tensor, "... 4"]:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_rotate(q: Shaped[Tensor, "... 4"], v: Shaped[Tensor, "... 3"]) -> Shaped[Tensor, "... 3"]:
    """Vectors v rotated by unit wxyz quaternions q."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def sphere_directions(n: int) -> Shaped[Tensor, "n 3"]:
    """Unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)


def rotate_sh1(sh1: Shaped[Tensor, "... M 3 3"], rot: Shaped[Tensor, "... 3 3"]) -> Shaped[Tensor, "... M 3 3"]:
    """Degree-1 SH rotated by rot (coefficients as w = (-c3, -c1, c2))."""
    c1, c2, c3 = sh1.unbind(-2)
    w = rot.to(sh1.dtype)[..., None, :, :] @ torch.stack([-c3, -c1, c2], -2)
    return torch.stack([-w[..., 1, :], w[..., 2, :], -w[..., 0, :]], -2)
