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


def depth_normals(depth: torch.Tensor, cam2world: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Depth maps along the optical axis (..., 1, H, W), cam2world (..., 4, 4), K (..., 3, 3) -> world
    normals (..., 3, H, W) of the surface they trace, facing the camera: the cross product of the
    back-projected pixels' central differences; 0 on the image border."""
    h, w = depth.shape[-2:]
    v, u = torch.meshgrid(
        torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij"
    )
    uv = torch.stack([u, v], -1).flatten(0, 1).to(depth)  # (H*W, 2)
    points = camera_directions(uv, intrinsics) * depth.flatten(-3)[..., None]  # (..., H*W, 3) camera frame
    points = points.unflatten(-2, (h, w))
    dx = points[..., 1:-1, 2:, :] - points[..., 1:-1, :-2, :]
    dy = points[..., 2:, 1:-1, :] - points[..., :-2, 1:-1, :]
    normal = F.normalize(torch.cross(dy, dx, dim=-1), dim=-1)  # x right, y down: dy x dx is towards the camera
    normal = normal @ cam2world[..., None, :3, :3].to(depth).mT
    return F.pad(normal.movedim(-1, -3), (1, 1, 1, 1))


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


def sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)
