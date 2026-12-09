"""3D Gaussians: one tensor per attribute, any shared leading dims."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Annotated as Shaped

import torch
from torch import Tensor

from gsod.structures.frame import SceneFrame
from gsod.utils.geometry import quat_mul, rotate_sh1, yaw_matrix, yaw_quat

SH_C0 = 0.28209479177387814  # degree-0 real SH constant (gsplat / 3DGS)


@dataclass
class Gaussians:
    """Centres mu, std devs along their axes scale, wxyz unit rotations quat, opacity; colour rgb in [0, 1]
    and degree-1 SH sh1, where there is one. Leading dims "..." shared, e.g. (B, K, G) or (B, N)."""

    mu: Shaped[Tensor, "... 3"]
    scale: Shaped[Tensor, "... 3"]
    quat: Shaped[Tensor, "... 4"]
    opacity: Shaped[Tensor, "..."]
    rgb: Shaped[Tensor, "... 3"] | None = None
    sh1: Shaped[Tensor, "... 3 3"] | None = None

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> Gaussians:
        """fn applied to every attribute there is (on the leading dims they share)."""
        return Gaussians(**{f.name: None if (v := getattr(self, f.name)) is None else fn(v) for f in fields(self)})

    def detach(self) -> Gaussians:
        return self.map(torch.Tensor.detach)

    @staticmethod
    def cat(parts: Sequence[Gaussians], dim: int) -> Gaussians:
        """Gaussians with the same attributes, joined along leading dim dim."""
        names = [f.name for f in fields(Gaussians) if getattr(parts[0], f.name) is not None]
        return Gaussians(**{name: torch.cat([getattr(p, name) for p in parts], dim) for name in names})

    def to_world(self, frame: SceneFrame) -> Gaussians:
        """Scene frame (leading dims B, ...) -> world: orientations and SH turned by the frame's yaw,
        then placed as aligned_to_world."""
        lead = self.mu.shape[1:-1]  # e.g. (M,) or (slots, G)
        out = self.map(lambda v: v.flatten(1, len(lead)))  # (B, M, ...)
        quat = yaw_quat(frame.yaw).to(out.quat.dtype)[..., None, :].expand_as(out.quat)
        out.quat = quat_mul(quat, out.quat)
        if out.sh1 is not None:
            out.sh1 = rotate_sh1(out.sh1, yaw_matrix(frame.yaw))
        out.mu = frame.points_to_world(out.mu)
        out.scale = out.scale * frame.scale.to(out.scale.dtype)[..., None, None]
        return out.map(lambda v: v.unflatten(1, lead))

    def aligned_to_world(self, frame: SceneFrame) -> Gaussians:
        """World-aligned scene-frame Gaussians (leading dims B, M; the floor's) -> world: moved and scaled."""
        return Gaussians(
            mu=frame.aligned_to_world(self.mu),
            scale=self.scale * frame.scale.to(self.scale.dtype)[..., None, None],
            quat=self.quat,
            opacity=self.opacity,
            rgb=self.rgb,
            sh1=self.sh1,
        )

    def sh_coefficients(self) -> tuple[Shaped[Tensor, "... 3"] | Shaped[Tensor, "... 4 3"], int | None]:
        """gsplat colours: rgb, or with sh1 SH coefficients; the SH degree."""
        rgb = self.rgb.float()
        if self.sh1 is None:
            return rgb.contiguous(), None
        dc = (rgb - 0.5) / SH_C0
        return torch.cat([dc[..., None, :], self.sh1.float()], -2).contiguous(), 1
