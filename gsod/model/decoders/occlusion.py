"""Self-occlusion within a slot: each centre's ray traced through the slot's other Gaussians, each
blocking with its peak density along the ray (as 3DGRT)."""

from __future__ import annotations

import torch

from gsod.structures import Gaussians
from gsod.utils.geometry import quat_rotate

ALPHA_MAX = 0.99  # one Gaussian never blocks all light (as 3DGS)


@torch.no_grad()
def transmittance(gaussians: Gaussians, dirs: torch.Tensor) -> torch.Tensor:
    """A slot's Gaussians per row (N, G, ...), unit directions from each centre (N, G, D, 3) -> light
    reaching each centre along each direction through the others (N, G, D), in [0, 1]; no gradient."""
    g = gaussians.mu.shape[1]
    to_local = (gaussians.quat * gaussians.quat.new_tensor([1.0, -1.0, -1.0, -1.0]))[:, None]  # (N, 1, Gj, 4)
    scale = gaussians.scale[:, None]
    # Ray i in occluder j's frame, units of its scale: origin a (N, Gi, Gj, 3), direction b (N, Gi, D, Gj, 3).
    offset = gaussians.mu[:, :, None] - gaussians.mu[:, None]
    a = quat_rotate(to_local.expand(*offset.shape[:-1], 4), offset) / scale
    b_shape = (*dirs.shape[:3], g, 3)
    b = quat_rotate(to_local[:, :, None].expand(*b_shape[:-1], 4), dirs[:, :, :, None].expand(b_shape))
    b = b / scale[:, :, None]
    ab, bb = (a[:, :, None] * b).sum(-1), (b * b).sum(-1)  # (N, Gi, D, Gj)
    ahead = -ab > 0  # the peak lies along the ray, not behind its origin
    d2 = ((a * a).sum(-1)[:, :, None] - ab**2 / bb).clamp_min(0.0)  # squared distance of the ray at its peak
    alpha = (gaussians.opacity[:, None, None] * torch.exp(-0.5 * d2)).clamp(max=ALPHA_MAX) * ahead
    alpha = alpha * (1.0 - torch.eye(g, device=alpha.device, dtype=alpha.dtype))[:, None]  # not itself
    return torch.log1p(-alpha).sum(-1).exp()
