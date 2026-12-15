"""3D Gaussians: one tensor per attribute, any shared leading dims."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace

import torch

from gsod.structures.frame import SceneFrame
from gsod.utils.rotations import quat_mul, rotate_sh1, yaw_matrix, yaw_quat

SH_C0 = 0.28209479177387814  # degree-0 real SH constant (gsplat / 3DGS)
IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)  # wxyz


@dataclass
class Gaussians:
    """Centres mu (..., 3), std devs along their axes scale (..., 3), wxyz unit rotations quat (..., 4),
    opacity (...); colour rgb (..., 3) in [0, 1] and degree-1 SH sh1 (..., 3, 3), where there is one."""

    mu: torch.Tensor
    scale: torch.Tensor
    quat: torch.Tensor
    opacity: torch.Tensor
    rgb: torch.Tensor | None = None
    sh1: torch.Tensor | None = None

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> Gaussians:
        """fn on every attribute there is (None kept) -> Gaussians."""
        return replace(self, **{f.name: fn(v) for f in fields(self) if (v := getattr(self, f.name)) is not None})

    def detach(self) -> Gaussians:
        """-> the same Gaussians without gradient."""
        return self.map(torch.Tensor.detach)

    @classmethod
    def cat(cls, parts: Sequence[Gaussians], dim: int) -> Gaussians:
        """Gaussians with the same attributes, joined along leading dim dim."""
        names = [f.name for f in fields(cls) if getattr(parts[0], f.name) is not None]
        return cls(**{name: torch.cat([getattr(p, name) for p in parts], dim) for name in names})

    def to_world(self, frame: SceneFrame) -> Gaussians:
        """Scene frame (B, ..., per-Gaussian dims) -> world: rotated, then placed."""
        lead = self.mu.shape[1:-1]  # e.g. (M,) or (slots, G)
        flat = self.map(lambda v: v.flatten(1, len(lead)))  # (B, M, ...)
        return flat.rotate(frame).place(frame).map(lambda v: v.unflatten(1, lead))

    def rotate(self, frame: SceneFrame) -> Gaussians:
        """Gaussians (B, M, ...) -> centres, orientations and SH rotated by the frame's yaw."""
        yaw = yaw_quat(frame.yaw).to(self.quat.dtype)[..., None, :].expand_as(self.quat)
        sh1 = None if self.sh1 is None else rotate_sh1(self.sh1, yaw_matrix(frame.yaw))
        return replace(self, mu=frame.rotate(self.mu), quat=quat_mul(yaw, self.quat), sh1=sh1)

    def place(self, frame: SceneFrame) -> Gaussians:
        """Gaussians (B, M, ...) -> scaled by the frame's R, moved to its centre: to_world without the rotation."""
        scale = self.scale * frame.scale.to(self.scale.dtype)[..., None, None]
        return replace(self, mu=frame.place(self.mu), scale=scale)

    def sh_coefficients(self) -> tuple[torch.Tensor, int | None]:
        """gsplat colours: rgb (..., N, 3), or with sh1 SH coefficients (..., N, 4, 3); the SH degree."""
        rgb = self.rgb.float()
        if self.sh1 is None:
            return rgb.contiguous(), None
        dc = (rgb - 0.5) / SH_C0
        return torch.cat([dc[..., None, :], self.sh1.float()], -2).contiguous(), 1
