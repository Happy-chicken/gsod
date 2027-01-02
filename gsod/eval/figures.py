"""Figures of one Scene, by name: each draws a panel (captioned tiles, numpy) of one view. Register a new one with
@figure; nothing here is written or sent (report.py does that)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from gsod.eval.scene import Scene

# Mask colours: background dark grey, label k PALETTE[(k-1) % 8].
MASK_BG = np.array([55, 55, 55], dtype=np.uint8)
PALETTE = np.array(
    [
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
    ],
    dtype=np.uint8,
)

Tiles = list[tuple[np.ndarray, str]]
Panels = dict[str, Tiles]  # "view<v>/<figure>" -> captioned tiles
FIGURES: dict[str, Callable[[Scene, int], Tiles]] = {}
PANEL_VIEWS = (0, 1)  # the input view and the first novel one


def figure(name: str):
    """Registers fn(scene, view) -> Tiles (empty: nothing for that view) as FIGURES[name]."""

    def register(fn: Callable[[Scene, int], Tiles]) -> Callable[[Scene, int], Tiles]:
        FIGURES[name] = fn
        return fn

    return register


def panels(scene: Scene, names: Sequence[str] | None = None, views: Sequence[int] = PANEL_VIEWS) -> Panels:
    """The named figures (all registered if None) of the scene's given views -> {"view<v>/<figure>": tiles}."""
    out = {}
    for v in (v for v in views if v < scene.n_views):
        for name in names or FIGURES:
            if tiles := FIGURES[name](scene, v):
                out[f"view{v}/{name}"] = tiles
    return out


def colorize(labels: np.ndarray, background=MASK_BG) -> np.ndarray:
    """Labels -> RGB: 0 (background) dark gray, k -> PALETTE[(k - 1) % 8]."""
    out = PALETTE[(labels.astype(np.int64) - 1) % len(PALETTE)]
    out[labels == 0] = background
    return out


def _rgb(chw: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (chw.float().clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()


# Box corners: 0-3 bottom, 4-7 top; point 8 the anchor.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_boxes(image: np.ndarray, uv: np.ndarray, slots: list[int]) -> np.ndarray:
    """Image (H, W, 3), each object slot's box corners and anchor in pixels (K-1, 9, 2; nan behind the camera)
    -> the image with the given slots' boxes and anchors (dots) in their mask colours."""
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for k in slots:
        if np.isnan(uv[k - 1]).any():
            continue
        p = [tuple(xy) for xy in uv[k - 1]]
        colour = tuple(PALETTE[(k - 1) % len(PALETTE)].tolist())
        for i, j in BOX_EDGES:
            draw.line([p[i], p[j]], fill=colour)
        a, b = p[8]
        draw.ellipse([a - 2, b - 2, a + 2, b + 2], fill=colour, outline=(255, 255, 255))
    return np.asarray(canvas)


def _slot_caption(row: dict) -> str:
    target = f" #{row['gt_object']}" if row["gt_object"] >= 0 else ""
    return f"s{row['slot']} {row['role']}{target}"


@figure("images")
def images(scene: Scene, v: int) -> Tiles:
    """Input, render, foreground with the boxes of the slots that draw something, background, GT and render masks."""
    parts = scene.parts
    shown = [row["slot"] for row in scene.slots if row["role"] != "empty"]
    tiles = [
        (_rgb(scene.images[v]), "input"),
        (_rgb(scene.rgb[v]), "render"),
        (draw_boxes(_rgb(parts.fg_rgb[0, v]), scene.box_uv[v], shown), "foreground"),
        (_rgb(parts.bg_rgb[0, v]), "background"),
    ]
    if scene.gt is not None:
        tiles.append((colorize(scene.gt[v]), "GT mask"))
    return [*tiles, (colorize(scene.mask[v]), "render mask")]


@figure("slots")
def slots(scene: Scene, v: int) -> Tiles:
    """Each object slot rendered alone, captioned with its role."""
    return [(_rgb(scene.parts.slot_rgb[0, v, row["slot"] - 1]), _slot_caption(row)) for row in scene.slots]


@figure("attention")
def attention(scene: Scene, v: int) -> Tiles:
    """Slot attention's argmax over view 0 (view 0 only)."""
    return [(colorize(scene.attn_mask), "attention mask")] if v == 0 else []


@figure("swaps")
def swaps(scene: Scene, v: int) -> Tiles:
    """The render, then with every block's code exchanged between two objects, then one block's, a tile each."""
    tiles = [(_rgb(rgb[v]), name) for name, rgb in scene.swaps.items()]
    return [(_rgb(scene.rgb[v]), "render"), *tiles] if tiles else []
