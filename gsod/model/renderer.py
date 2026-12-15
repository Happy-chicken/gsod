"""Renderer: world object and floor Gaussians -> every view's image, all blended together; per-slot masks and
colours from the same blending. No parameters: plain functions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from gsod.structures import Gaussians
from gsod.utils.splatter import splat, splat_features


@dataclass
class Render:
    """Every view: rgb (B, V, 3, H, W); foreground fg_rgb (B, V, 3, H, W); each object slot's slot_rgb
    (B, V, K-1, 3, H, W); the floor alone bg_rgb (B, V, 3, H, W); per-slot weights slot_alpha (B, V, K, H, W),
    0 = background; their argmax mask_idx (B, V, H, W); in training, each pixel's object weight object_alpha
    (B, V, H, W), with gradient."""

    rgb: torch.Tensor
    fg_rgb: torch.Tensor
    slot_rgb: torch.Tensor
    bg_rgb: torch.Tensor
    slot_alpha: torch.Tensor
    mask_idx: torch.Tensor
    object_alpha: torch.Tensor | None = None


def merge(objects: Gaussians, floor: Gaussians) -> Gaussians:
    """Object (B, K-1, G, ...) and floor (B, M, ...) Gaussians -> every Gaussian (B, N, ...), objects first."""
    return Gaussians.cat([objects.map(lambda v: v.flatten(1, 2)), floor], 1)


def render(objects: Gaussians, floor: Gaussians, cams: dict, training: bool) -> Render:
    """World object and floor Gaussians, splat's camera keywords (B, V views) -> every view's Render;
    training: also each pixel's object weight, with gradient."""
    b, n_obj, n_gauss = objects.mu.shape[:3]
    device = objects.mu.device
    # Each Gaussian's slot (N,), objects first as merge puts them; 0 = floor.
    ids = torch.cat(
        [
            torch.arange(1, n_obj + 1, device=device).repeat_interleave(n_gauss),
            torch.zeros(floor.mu.shape[1], dtype=torch.long, device=device),
        ]
    )
    every = merge(objects, floor)
    out = splat(every, **cams)
    object_alpha = None
    if training:  # each pixel's object weight (B, V, H, W), with gradient, for the pixel entropy
        is_object = (ids > 0).to(every.mu.dtype)[:, None].expand(b, -1, -1)  # (B, N, 1)
        object_alpha = splat_features(every, **cams, features=is_object).features[:, :, 0]
    weights, slot_rgb = _decompose(every, ids, n_obj, out.alpha, cams)

    return Render(
        rgb=out.rgb,
        fg_rgb=slot_rgb.sum(2),
        slot_rgb=slot_rgb,
        bg_rgb=splat(floor.detach(), **cams).rgb,
        slot_alpha=weights,
        mask_idx=weights.argmax(dim=2),
        object_alpha=object_alpha,
    )


@torch.no_grad()
def _decompose(
    every: Gaussians, ids: torch.Tensor, n_obj: int, alpha: torch.Tensor, cams: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every Gaussian (B, N, ...), its slot ids (N,), the blend's alpha (B, V, 1, H, W) -> per-slot weights
    (B, V, K, H, W; 0 = floor and uncovered), each object slot's colour (B, V, K-1, 3, H, W); no gradient."""
    every = every.detach()
    onehot = F.one_hot(ids, n_obj + 1).float().expand(every.mu.shape[0], -1, -1)  # (B, N, K)
    obj_rgb = (onehot[..., 1:, None] * every.rgb[..., None, :]).flatten(-2)
    parts = splat_features(every, **cams, features=torch.cat([onehot, obj_rgb], -1)).features
    weights = parts[:, :, : n_obj + 1].clone()
    weights[:, :, 0] += 1.0 - alpha[:, :, 0]
    return weights, parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
