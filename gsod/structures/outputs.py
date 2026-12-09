"""What the model returns: its render, the slots' boxes, and what the losses need."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import torch

from gsod.structures.boxes import ObjectBox
from gsod.structures.frame import SceneFrame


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

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> Render:
        """fn on every tensor there is."""
        return Render(**{f.name: None if (v := getattr(self, f.name)) is None else fn(v) for f in fields(self)})


@dataclass
class ModelOutput:
    """The final render; slot attention attn (B, K, s*s); the object slots' boxes and view 0's frame they are
    in; the refine's and grid's opacities (B, K-1, G), for the opacity loss; each earlier stage's render
    rgb_aux (B, stages, V', 3, H, W)."""

    render: Render
    attn: torch.Tensor
    box: ObjectBox
    frame: SceneFrame
    opacity: torch.Tensor
    rgb_aux: torch.Tensor
