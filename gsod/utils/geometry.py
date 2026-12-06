"""Cameras, quaternions, sphere directions.

World: +z up, floor at z = 0; cameras OpenCV, cam2world 4x4; intrinsics K 3x3 in pixels of the
(resized) image, pixel centres at integers.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# Cameras: K, pixels <-> rays.


def default_intrinsics(size: tuple[int, int], focal_ratio) -> torch.Tensor:
    """Image (H, W), focal ratio (fx / W, fy / H) -> K (3, 3), principal point at the centre."""
    h, w = size
    return torch.tensor(
        [[focal_ratio[0] * w, 0.0, (w - 1) / 2], [0.0, focal_ratio[1] * h, (h - 1) / 2], [0.0, 0.0, 1.0]]
    )


def camera_directions(uv: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Pixels (..., N, 2), K (..., 3, 3) -> camera-frame ray directions (..., N, 3), z = 1."""
    uv1 = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
    return uv1 @ torch.linalg.inv(intrinsics).to(uv.dtype).mT


def project(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Camera-frame points (..., N, 3), K (..., 3, 3) -> pixels (..., N, 2)."""
    p = points @ intrinsics.to(points.dtype).mT
    return p[..., :2] / p[..., 2:].clamp_min(1e-4)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (..., 4) wxyz quaternions."""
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


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Vectors v (..., 3) rotated by unit wxyz quaternions q (..., 4)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_from_matrix(rot: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> unit wxyz quaternions (..., 4) (Shepperd: from the largest of
    4w^2, 4x^2, 4y^2, 4z^2; every candidate kept finite, so the gradient is too)."""
    m = rot
    diag = m.diagonal(dim1=-2, dim2=-1)
    sign = diag.new_tensor([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    four = 1.0 + diag @ sign.T  # (..., 4): 4w^2, 4x^2, 4y^2, 4z^2
    s = four.clamp_min(1e-8).sqrt()  # 2|w|, 2|x|, 2|y|, 2|z|
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    d, e, f = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    s0, s1, s2, s3 = s.unbind(-1)
    candidates = torch.stack(
        [
            torch.stack([s0 * s0, a, b, c], -1) / (2.0 * s0)[..., None],
            torch.stack([a, s1 * s1, d, e], -1) / (2.0 * s1)[..., None],
            torch.stack([b, d, s2 * s2, f], -1) / (2.0 * s2)[..., None],
            torch.stack([c, e, f, s3 * s3], -1) / (2.0 * s3)[..., None],
        ],
        -2,
    )  # (..., 4 candidates, 4)
    best = four.argmax(-1)[..., None, None].expand(*four.shape[:-1], 1, 4)
    return F.normalize(candidates.gather(-2, best)[..., 0, :], dim=-1)


def sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)
