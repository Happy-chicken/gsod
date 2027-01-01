"""Renderer: render, the objects with the background into every view, all blended together; decompose, the same
blending split per slot, for eval. No parameters."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from gsod.structures import Cameras, Gaussians
from gsod.utils.splatter import splat, view_colours


@dataclass
class Rendered:
    """Every view's rgb (B, V, 3, H, W); in training, each pixel's object weight object_alpha (B, V, H, W), with
    gradient."""

    rgb: torch.Tensor
    object_alpha: torch.Tensor | None = None


@dataclass
class Decomposition:
    """Every view: per-slot weights slot_alpha (B, V, K, H, W), 0 = background and uncovered; their argmax mask_idx
    (B, V, H, W); each object slot's slot_rgb (B, V, K-1, 3, H, W), their sum fg_rgb; the background alone bg_rgb."""

    slot_alpha: torch.Tensor
    mask_idx: torch.Tensor
    slot_rgb: torch.Tensor
    fg_rgb: torch.Tensor
    bg_rgb: torch.Tensor


def merge(objects: Gaussians, background: Gaussians) -> Gaussians:
    """Object (B, K-1, G, ...) and background (B, M, ...) Gaussians -> every Gaussian (B, N, ...), objects first."""
    return Gaussians.cat([objects.map(lambda v: v.flatten(1, 2)), background], 1)


def render(objects: Gaussians, background: Gaussians, cams: Cameras, training: bool) -> Rendered:
    """World object (B, K-1, G, ...) and background (B, M, ...) Gaussians, cameras (B, V views) -> Rendered;
    object_alpha in training only."""
    every = merge(objects, background)
    if not training:
        return Rendered(splat(every, cams)[0])
    # Colours and object weights in one pass.
    colours = view_colours(every, cams)  # (B, V, N, 3)
    n_obj = objects.mu.shape[1] * objects.mu.shape[2]
    is_object = (torch.arange(every.mu.shape[1], device=colours.device) < n_obj).to(colours.dtype)  # objects first
    blended, _ = splat(every, cams, torch.cat([colours, is_object[:, None].expand_as(colours[..., :1])], -1))
    return Rendered(rgb=blended[:, :, :3], object_alpha=blended[:, :, 3])


@torch.no_grad()
def decompose(objects: Gaussians, background: Gaussians, cams: Cameras) -> Decomposition:
    """World object (B, K-1, G, ...) and background (B, M, ...) Gaussians, cameras (B, V views) -> their
    Decomposition, from the same blending as render's rgb; no gradient."""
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
    onehot = F.one_hot(ids, n_obj + 1).float().expand(b, -1, -1)  # (B, N, K)
    obj_rgb = (onehot[..., 1:, None] * every.rgb[..., None, :]).flatten(-2)
    parts, alpha = splat(every, cams, torch.cat([onehot, obj_rgb], -1))
    weights = parts[:, :, : n_obj + 1].clone()
    weights[:, :, 0] += 1.0 - alpha[:, :, 0]
    slot_rgb = parts[:, :, n_obj + 1 :].unflatten(2, (n_obj, 3))
    return Decomposition(
        slot_alpha=weights,
        mask_idx=weights.argmax(dim=2),
        slot_rgb=slot_rgb,
        fg_rgb=slot_rgb.sum(2),
        bg_rgb=splat(background, cams)[0],
    )
