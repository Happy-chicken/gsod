"""Cameras, the scene frame, and moving Gaussians from it to the world.

World: +z up, floor at z = 0; cameras OpenCV, cam2world 4x4; intrinsics K
3x3 in pixels of the (resized) image, pixel centres at integers. Scene frame: world turned so view 0
looks along +x, centred where its optical axis meets the floor, scaled by
1 / R (R: radius of the largest floor disc view 0 sees about that point).
"""

from __future__ import annotations

import math
from typing import NamedTuple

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


def view0_pixels(points: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3) -> view-0 pixels (B, N, 2); no gradient to the points."""
    return project((points.detach() - frame.origin[:, None]) @ frame.rot, frame.intrinsics)


def pixel_size(points: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3) -> one view-0 pixel at their depth (B, N), scene units; no gradient."""
    depth = ((points.detach() - frame.origin[:, None]) @ frame.rot)[..., 2].clamp_min(1e-4)
    k = frame.intrinsics
    return depth / (k[:, 0, 0] * k[:, 1, 1]).sqrt()[:, None]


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


# Rotations about +z (the scene frame's yaw) of points, Gaussians and their SH.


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


# Triangle meshes on the unit sphere (icospheres), faces counter-clockwise seen from outside.


def mesh_edges(faces: torch.Tensor) -> torch.Tensor:
    """Faces (F, 3) -> each edge once (E, 2), its two vertices in increasing order."""
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(-1).values
    return torch.unique(edges, dim=0)


def subdivide(dirs: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A mesh on the unit sphere (V, 3), (F, 3) -> each face split in 4 at its edges' midpoints (pushed
    back onto the sphere): vertices (V + E, 3), the old ones first; faces (4F, 3), face f's children
    at f, F + f, 2F + f, 3F + f; each vertex's two parents (V + E, 2) (an old vertex: itself twice)."""
    n_verts, n_faces = dirs.shape[0], faces.shape[0]
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(-1).values
    unique, which = torch.unique(edges, dim=0, return_inverse=True)
    mid = n_verts + which.view(3, n_faces)  # the midpoints of each face's edges 01, 12, 20
    a, b, c = faces.unbind(-1)
    m01, m12, m20 = mid.unbind(0)
    children = [(a, m01, m20), (m01, b, m12), (m20, m12, c), (m01, m12, m20)]
    old = torch.arange(n_verts, device=faces.device)[:, None].expand(-1, 2)
    return (
        torch.cat([dirs, F.normalize(dirs[unique].mean(1), dim=-1)]),
        torch.cat([torch.stack(face, -1) for face in children]),
        torch.cat([old, unique]),
    )


def icosphere(level: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The icosahedron subdivided level times -> unit vertices (10 * 4^level + 2, 3), faces
    (20 * 4^level, 3)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    dirs = torch.tensor(
        [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]  # fmt: skip
    )
    dirs = F.normalize(dirs, dim=-1)
    faces = torch.tensor(
        [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
         [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
         [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]  # fmt: skip
    )
    # Counter-clockwise from outside: the normal along the centre's direction.
    x = dirs[faces]
    outward = (torch.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1) * x.mean(1)).sum(-1) > 0
    faces = torch.where(outward[:, None], faces, faces[:, [0, 2, 1]])
    for _ in range(level):
        dirs, faces, _ = subdivide(dirs, faces)
    return dirs, faces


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
