"""A slot's Gaussians: Object = Geometry (mesh + a frame per Gaussian) + Appearance."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch

from gsod.utils.geometry import quat_rotate

# A face's appearance (LookHead): log-scales (3), colour residual (3), SH degree 1 (9); the points'
# opacity after them.
LOOK = 15
SH1 = slice(6, 15)
# A wxyz quaternion times this: its inverse (unit quaternions).
CONJUGATE = (1.0, -1.0, -1.0, -1.0)


@dataclass
class Geometry:
    """A slot's shape (B*K, ...): mesh vertices p (V, 3, box coordinates before tanh) and verts (V, 3, scene); a
    frame per Gaussian: mu (F, 3), quat (F, 4), sigma (F, 1)."""

    p: torch.Tensor
    verts: torch.Tensor
    mu: torch.Tensor
    quat: torch.Tensor
    sigma: torch.Tensor


@dataclass
class Appearance:
    """Per Gaussian (B*K, F, ...): log-scales (3, units of sigma), colour logit (3), SH degree 1 (3, 3),
    opacity."""

    log_scale: torch.Tensor
    colour: torch.Tensor
    sh1: torch.Tensor
    opacity: torch.Tensor

    def shifted(self, residual: torch.Tensor) -> Appearance:
        """Residual (B*K, F, LOOK): log-scales, colour logit, SH -> this appearance moved by it."""
        return replace(
            self,
            log_scale=self.log_scale + residual[..., :3],
            colour=self.colour + residual[..., 3:6],
            sh1=self.sh1 + residual[..., SH1].unflatten(-1, (3, 3)),
        )


@dataclass
class Object:
    """A slot's Gaussians as geometry and appearance (B*K, ...)."""

    geometry: Geometry
    appearance: Appearance

    def unflatten(self, shape: tuple[int, int]) -> Object:
        """(B*K, ...) -> (B, K, ...)."""

        def split(part):
            return replace(part, **{f.name: getattr(part, f.name).unflatten(0, shape) for f in fields(part)})

        return Object(split(self.geometry), split(self.appearance))

    def gaussians(self) -> dict[str, torch.Tensor]:
        """-> the splatter's Gaussians (..., F, ...)."""
        geo, look = self.geometry, self.appearance
        return {
            "mu": geo.mu,
            "scale": geo.sigma * look.log_scale.exp(),
            "quat": geo.quat,
            "opacity": look.opacity,
            "rgb": torch.sigmoid(look.colour),
            "sh1": look.sh1,
        }


def normal_offset(points: Object, surface: Object) -> torch.Tensor:
    """Points and the surface they left (..., F) -> each point's offset along its face's normal (..., F), units
    of sigma."""
    geo = surface.geometry
    local = quat_rotate(geo.quat * geo.quat.new_tensor(CONJUGATE), points.geometry.mu - geo.mu)
    return local[..., 2] / geo.sigma[..., 0]
