"""Closed triangle meshes on the unit sphere (icospheres) and their geometry: normals, edge lengths,
a Gaussian frame per face. Faces counter-clockwise seen from outside."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.utils.geometry import quat_from_matrix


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


def _length(x: torch.Tensor) -> torch.Tensor:
    """|x| over the last dim, kept; its gradient finite at 0."""
    return (x.square().sum(-1, keepdim=True) + 1e-12).sqrt()


class Mesh(nn.Module):
    """A closed triangle mesh (genus 0) of fixed connectivity, its vertices given by their
    directions on the unit sphere (its template): buffers only."""

    def __init__(self, dirs: torch.Tensor, faces: torch.Tensor):
        super().__init__()
        edges = mesh_edges(faces)
        assert dirs.shape[0] - edges.shape[0] + faces.shape[0] == 2, "not a closed genus-0 mesh"
        degree = torch.zeros(dirs.shape[0]).index_add(0, edges.flatten(), torch.ones(edges.numel()))
        x = dirs[faces]
        self.register_buffer("dirs", dirs, persistent=False)  # (V, 3)
        self.register_buffer("faces", faces, persistent=False)  # (F, 3)
        self.register_buffer("edges", edges, persistent=False)  # (E, 2)
        self.register_buffer("degree", degree[:, None], persistent=False)  # (V, 1)
        self.register_buffer("face_dirs", F.normalize(x.mean(1), dim=-1), persistent=False)  # (F, 3)
        self.register_buffer("face_edge", F.normalize(x[:, 1] - x[:, 0], dim=-1), persistent=False)  # (F, 3)

    def vertex_normals(self, x: torch.Tensor) -> torch.Tensor:
        """Vertices (B*K, V, 3) -> unit normals (B*K, V, 3), their faces' area-weighted."""
        corners = x[:, self.faces]
        cross = torch.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0], dim=-1)
        summed = torch.zeros_like(x).index_add(1, self.faces.flatten(), cross.repeat_interleave(3, 1))
        return summed / _length(summed)

    def spacing(self, x: torch.Tensor) -> torch.Tensor:
        """Vertices (B*K, V, 3) -> the mean length of the edges at each (B*K, V, 1)."""
        length = _length(x[:, self.edges[:, 0]] - x[:, self.edges[:, 1]])  # (B*K, E, 1)
        total = torch.zeros_like(x[..., :1]).index_add(1, self.edges.flatten(), length.repeat_interleave(2, 1))
        return total / self.degree

    def frames(self, verts: torch.Tensor, pixel: torch.Tensor) -> dict[str, torch.Tensor]:
        """Vertices (B*K, V, 3), a view-0 pixel per face (B*K, F, 1) -> per face "mu" (centre), "quat"
        (first edge, normal last), "sigma" (pixel + half the mean edge)."""
        x = verts[:, self.faces]  # (B*K, F, 3, 3)
        e01, e12, e20 = x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 1], x[:, :, 0] - x[:, :, 2]
        normal = torch.cross(e01, -e20, dim=-1) + pixel * self.face_dirs
        normal = normal / _length(normal)
        tangent = e01 + pixel * self.face_edge
        tangent = tangent - (tangent * normal).sum(-1, keepdim=True) * normal
        tangent = tangent / _length(tangent)
        rot = torch.stack([tangent, torch.cross(normal, tangent, dim=-1), normal], -1)  # columns: the axes
        mean_edge = (_length(e01) + _length(e12) + _length(e20)) / 3.0
        return {"mu": x.mean(2), "quat": quat_from_matrix(rot), "sigma": pixel + 0.5 * mean_edge}
