"""What the model returns: its render, the slots' boxes, and what the losses need."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Annotated as Shaped

from torch import Tensor


def _map(obj, fn: Callable[[Tensor], Tensor]):
    """fn on every tensor of a dataclass of tensors (nested ones too; None kept)."""
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = v if v is None else v.map(fn) if hasattr(v, "map") else fn(v)
    return type(obj)(**out)


@dataclass
class Render:
    """Every view: rgb; the foreground fg_rgb; each object slot's slot_rgb; the floor alone bg_rgb; per-slot
    weights slot_alpha, 0 = background; their argmax mask_idx; in training, each pixel's object weight
    object_alpha, with gradient. K: every slot, the background's first."""

    rgb: Shaped[Tensor, "B V 3 H W"]
    fg_rgb: Shaped[Tensor, "B V 3 H W"]
    slot_rgb: Shaped[Tensor, "B V K-1 3 H W"]
    bg_rgb: Shaped[Tensor, "B V 3 H W"]
    slot_alpha: Shaped[Tensor, "B V K H W"]
    mask_idx: Shaped[Tensor, "B V H W"]
    object_alpha: Shaped[Tensor, "B V H W"] | None = None

    map = _map


@dataclass
class Boxes:
    """Each object slot's box: half sizes extent, scene units; corners and anchor_init, world; presence."""

    extent: Shaped[Tensor, "B K-1 3"]
    corners: Shaped[Tensor, "B K-1 8 3"]
    anchor_init: Shaped[Tensor, "B K-1 3"]
    presence: Shaped[Tensor, "B K-1"]

    map = _map


@dataclass
class ModelOutput:
    """The final render; slot attention attn; the boxes; the refine's and grid's opacities, for the opacity
    loss; each earlier stage's render rgb_aux (in training, only the first AUX_VIEWS views)."""

    render: Render
    attn: Shaped[Tensor, "B K s*s"]
    boxes: Boxes
    opacity: Shaped[Tensor, "B K-1 G"]
    rgb_aux: Shaped[Tensor, "B stages V 3 H W"]

    map = _map
