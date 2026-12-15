"""Renderer, every render of a step: the final Gaussians with the background into every view, all blended together, with
per-slot masks and colours from the same blending; the earlier stages for the aux losses. No parameters."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from gsod.structures import Cameras, Gaussians
from gsod.utils.splatter import splat, splat_features

# Views the earlier stages' renders (the sketch, the refine) cover in training: view 0 and the next
# (a random novel view: training shuffles the others). Every view in eval.
AUX_VIEWS = 2


@dataclass
class Rendered:
    """Every view: rgb (B, V, 3, H, W); foreground fg_rgb (B, V, 3, H, W); each object slot's slot_rgb
    (B, V, K-1, 3, H, W); the background alone bg_rgb (B, V, 3, H, W); per-slot weights slot_alpha (B, V, K, H, W),
    0 = background; their argmax mask_idx (B, V, H, W); each earlier stage's rgb_aux (B, stages, V', 3, H, W);
    in training, each pixel's object weight object_alpha (B, V, H, W), with gradient."""

    rgb: torch.Tensor
    fg_rgb: torch.Tensor
    slot_rgb: torch.Tensor
    bg_rgb: torch.Tensor
    slot_alpha: torch.Tensor
    mask_idx: torch.Tensor
    rgb_aux: torch.Tensor
    object_alpha: torch.Tensor | None = None


def merge(objects: Gaussians, background: Gaussians) -> Gaussians:
    """Object (B, K-1, G, ...) and background (B, M, ...) Gaussians -> every Gaussian (B, N, ...), objects first."""
    return Gaussians.cat([objects.map(lambda v: v.flatten(1, 2)), background], 1)


def render(stages: list[Gaussians], background: Gaussians, cams: Cameras, training: bool) -> Rendered:
    """Each stage's world object Gaussians (B, K-1, G, ...), the final ones last, world background (B, M, ...),
    cameras (B, V views) -> Rendered; training: the earlier stages in AUX_VIEWS views only, and the object weight."""
    *earlier, objects = stages
    b, n_obj, n_gauss = objects.mu.shape[:3]
    device = objects.mu.device
    # Each Gaussian's slot (N,), objects first as merge puts them; 0 = background.
    ids = torch.cat(
        [
            torch.arange(1, n_obj + 1, device=device).repeat_interleave(n_gauss),
            torch.zeros(background.mu.shape[1], dtype=torch.long, device=device),
        ]
    )
    every = merge(objects, background)
    out = splat(every, cams)
    object_alpha = None
    if training:  # each pixel's object weight (B, V, H, W), with gradient, for the pixel entropy
        is_object = (ids > 0).to(every.mu.dtype)[:, None].expand(b, -1, -1)  # (B, N, 1)
        object_alpha = splat_features(every, cams, features=is_object).features[:, :, 0]
    weights, slot_rgb = _decompose(every, ids, n_obj, out.alpha, cams)
    aux_cams = cams.first(AUX_VIEWS) if training else cams

    return Rendered(
        rgb=out.rgb,
        fg_rgb=slot_rgb.sum(2),
        slot_rgb=slot_rgb,
        bg_rgb=splat(background.detach(), cams).rgb,
        slot_alpha=weights,
        mask_idx=weights.argmax(dim=2),
        rgb_aux=torch.stack([splat(merge(g, background), aux_cams).rgb for g in earlier], 1),
        object_alpha=object_alpha,
    )


@torch.no_grad()
def _decompose(
    every: Gaussians, ids: torch.Tensor, n_obj: int, alpha: torch.Tensor, cams: Cameras
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every Gaussian (B, N, ...), its slot ids (N,), the blend's alpha (B, V, 1, H, W) -> per-slot weights
    (B, V, K, H, W; 0 = background and uncovered), each object slot's colour (B, V, K-1, 3, H, W); no gradient."""
    every = every.detach()
    onehot = F.one_hot(ids, n_obj + 1).float().expand(every.mu.shape[0], -1, -1)  # (B, N, K)
    obj_rgb = (onehot[..., 1:, None] * every.rgb[..., None, :]).flatten(-2)
    parts = splat_features(every, cams, features=torch.cat([onehot, obj_rgb], -1)).features
    weights = parts[:, :, : n_obj + 1].clone()
    weights[:, :, 0] += 1.0 - alpha[:, :, 0]
    return weights, parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
