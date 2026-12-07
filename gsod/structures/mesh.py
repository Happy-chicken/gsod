"""A closed triangle mesh from PyTorch3D's icosphere and its geometry: edge lengths, a Gaussian frame per
face, its regularity (Laplacian, normal consistency). Faces counter-clockwise seen from outside."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pytorch3d.loss import mesh_laplacian_smoothing, mesh_normal_consistency
from pytorch3d.structures import Meshes
from pytorch3d.utils import ico_sphere
from torch import nn

from gsod.utils.geometry import quat_from_matrix


def _length(x: torch.Tensor) -> torch.Tensor:
    """|x| over the last dim, kept; its gradient finite at 0."""
    return (x.square().sum(-1, keepdim=True) + 1e-12).sqrt()


class Mesh(nn.Module):
    """PyTorch3D's icosphere of this level: a closed genus-0 mesh of fixed connectivity, its vertices
    given by their directions on the unit sphere (its template); buffers only."""

    def __init__(self, level: int):
        super().__init__()
        sphere = ico_sphere(level)
        dirs, faces = sphere.verts_packed(), sphere.faces_packed()
        # Counter-clockwise from outside: the normal along the centre's direction.
        x = dirs[faces]
        outward = (torch.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1) * x.mean(1)).sum(-1) > 0
        faces = torch.where(outward[:, None], faces, faces[:, [0, 2, 1]])
        edges = sphere.edges_packed()
        assert dirs.shape[0] - edges.shape[0] + faces.shape[0] == 2, "not a closed genus-0 mesh"
        degree = torch.zeros(dirs.shape[0]).index_add(0, edges.flatten(), torch.ones(edges.numel()))
        x = dirs[faces]
        self.register_buffer("dirs", dirs, persistent=False)  # (V, 3)
        self.register_buffer("faces", faces, persistent=False)  # (F, 3)
        self.register_buffer("edges", edges, persistent=False)  # (E, 2)
        self.register_buffer("degree", degree[:, None], persistent=False)  # (V, 1)
        self.register_buffer("face_dirs", F.normalize(x.mean(1), dim=-1), persistent=False)  # (F, 3)
        self.register_buffer("face_edge", F.normalize(x[:, 1] - x[:, 0], dim=-1), persistent=False)  # (F, 3)

    def meshes(self, x: torch.Tensor) -> Meshes:
        """Vertices (B*K, V, 3) -> PyTorch3D Meshes (B*K of them, these faces)."""
        return Meshes(verts=x, faces=self.faces.repeat(x.shape[0], 1, 1))

    def regularity(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vertices (B*K, V, 3) -> uniform Laplacian smoothing, normal consistency (scalars, PyTorch3D)."""
        meshes = self.meshes(x)
        return mesh_laplacian_smoothing(meshes, method="uniform"), mesh_normal_consistency(meshes)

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
