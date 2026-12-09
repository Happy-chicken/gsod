"""What the model returns: its render, the slots' boxes, and what the losses need."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import torch


def _map(obj, fn: Callable[[torch.Tensor], torch.Tensor]):
    """fn on every tensor of a dataclass of tensors (nested ones too; None kept)."""
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = v if v is None else v.map(fn) if hasattr(v, "map") else fn(v)
    return type(obj)(**out)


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

    map = _map


@dataclass
class Boxes:
    """Each object slot's box: half sizes extent (B, K-1, 3), scene units; corners (B, K-1, 8, 3), world;
    anchor_init (B, K-1, 3), world; presence (B, K-1)."""

    extent: torch.Tensor
    corners: torch.Tensor
    anchor_init: torch.Tensor
    presence: torch.Tensor

    map = _map


@dataclass
class ModelOutput:
    """The final render; slot attention attn (B, K, s*s); the boxes; the refine's and grid's opacities
    (B, K-1, G), for the opacity loss; each earlier stage's render rgb_aux (B, stages, V', 3, H, W)."""

    render: Render
    attn: torch.Tensor
    boxes: Boxes
    opacity: torch.Tensor
    rgb_aux: torch.Tensor

    map = _map
