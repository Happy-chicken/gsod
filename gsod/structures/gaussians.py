"""3D Gaussians: one tensor per attribute, any shared leading dims."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import torch

from gsod.structures.frame import SceneFrame
from gsod.utils.geometry import quat_mul, quat_rotate, rotate_sh1, yaw_matrix, yaw_quat

SH_C0 = 0.28209479177387814  # degree-0 real SH constant (gsplat / 3DGS)
ALPHA_MAX = 0.99  # one Gaussian never blocks all light (as 3DGS)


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

    def to_world(self, frame: SceneFrame, rotate: bool = True) -> Gaussians:
        """Scene frame (B, ..., per-Gaussian dims) -> world: positions moved, sizes scaled, orientations
        and SH turned by the frame's yaw (unless rotate=False)."""
        lead = self.mu.shape[1:-1]  # e.g. (M,) or (slots, G)
        out = self.map(lambda v: v.flatten(1, len(lead)))  # (B, M, ...)
        if rotate:
            quat = yaw_quat(frame.yaw).to(out.quat.dtype)[..., None, :].expand_as(out.quat)
            out.quat = quat_mul(quat, out.quat)
            if out.sh1 is not None:
                out.sh1 = rotate_sh1(out.sh1, yaw_matrix(frame.yaw))
        out.mu = frame.points_to_world(out.mu, rotate)
        out.scale = out.scale * frame.scale.to(out.scale.dtype)[..., None, None]
        return out.map(lambda v: v.unflatten(1, lead))

    def sh_coefficients(self) -> tuple[torch.Tensor, int | None]:
        """gsplat colours: rgb (..., N, 3), or with sh1 SH coefficients (..., N, 4, 3); the SH degree."""
        rgb = self.rgb.float()
        if self.sh1 is None:
            return rgb.contiguous(), None
        dc = (rgb - 0.5) / SH_C0
        return torch.cat([dc[..., None, :], self.sh1.float()], -2).contiguous(), 1

    @torch.no_grad()
    def transmittance(self, dirs: torch.Tensor) -> torch.Tensor:
        """One set per row (N, G, ...), unit directions from each centre (N, G, D, 3) -> light reaching each
        centre along each, through the set's others (N, G, D); each blocks with its peak density on the ray
        (as 3DGRT); no gradient."""
        g = self.mu.shape[1]
        to_local = (self.quat * self.quat.new_tensor([1.0, -1.0, -1.0, -1.0]))[:, None]  # (N, 1, Gj, 4)
        scale = self.scale[:, None]
        # Ray i in occluder j's frame, units of its scale: origin a (N, Gi, Gj, 3), direction b (N, Gi, D, Gj, 3).
        offset = self.mu[:, :, None] - self.mu[:, None]
        a = quat_rotate(to_local.expand(*offset.shape[:-1], 4), offset) / scale
        b_shape = (*dirs.shape[:3], g, 3)
        b = quat_rotate(to_local[:, :, None].expand(*b_shape[:-1], 4), dirs[:, :, :, None].expand(b_shape))
        b = b / scale[:, :, None]
        ab, bb = (a[:, :, None] * b).sum(-1), (b * b).sum(-1)  # (N, Gi, D, Gj)
        ahead = -ab > 0  # the peak lies along the ray, not behind its origin
        d2 = ((a * a).sum(-1)[:, :, None] - ab**2 / bb).clamp_min(0.0)  # squared distance of the ray at its peak
        alpha = (self.opacity[:, None, None] * torch.exp(-0.5 * d2)).clamp(max=ALPHA_MAX) * ahead
        alpha = alpha * (1.0 - torch.eye(g, device=alpha.device, dtype=alpha.dtype))[:, None]  # not itself
        return torch.log1p(-alpha).sum(-1).exp()
