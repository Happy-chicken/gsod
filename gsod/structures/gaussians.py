"""3D Gaussians: one tensor per attribute, any shared leading dims."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import torch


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
        """fn applied to every attribute there is (on the leading dims they share)."""
        return Gaussians(**{f.name: None if (v := getattr(self, f.name)) is None else fn(v) for f in fields(self)})

    def detach(self) -> Gaussians:
        return self.map(torch.Tensor.detach)

    @staticmethod
    def cat(parts: Sequence[Gaussians], dim: int) -> Gaussians:
        """Gaussians with the same attributes, joined along leading dim dim."""
        names = [f.name for f in fields(Gaussians) if getattr(parts[0], f.name) is not None]
        return Gaussians(**{name: torch.cat([getattr(p, name) for p in parts], dim) for name in names})
