"""A slot's Gaussians: Object = Geometry (where they are) + Appearance (how they look)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class Geometry:
    """Per Gaussian (B*K, G, ...): p (3, box coordinates before tanh), mu (3, scene), quat (4, wxyz)."""

    p: torch.Tensor
    mu: torch.Tensor
    quat: torch.Tensor


@dataclass
class Appearance:
    """Per Gaussian (B*K, G, ...): scale (3, scene), colour logit (3), SH degree 1 (3, 3), opacity."""

    scale: torch.Tensor
    colour: torch.Tensor
    sh1: torch.Tensor
    opacity: torch.Tensor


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
        """-> the splatter's Gaussians (..., G, ...)."""
        geo, look = self.geometry, self.appearance
        return {
            "mu": geo.mu,
            "scale": look.scale,
            "quat": geo.quat,
            "opacity": look.opacity,
            "rgb": torch.sigmoid(look.colour),
            "sh1": look.sh1,
        }
