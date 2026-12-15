"""Image panels of one scene: captioned tiles, saved as PNGs (report.py sends them to W&B)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gsod.eval.metrics import upsample_labels
from gsod.utils.io import save_png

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


def colorize(labels: np.ndarray, background=MASK_BG) -> np.ndarray:
    """Labels -> RGB: 0 (background) dark gray, k -> PALETTE[(k - 1) % 8]."""
    out = PALETTE[(labels.astype(np.int64) - 1) % len(PALETTE)]
    out[labels == 0] = background
    return out


def _rgb(chw: np.ndarray) -> np.ndarray:
    """(3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (np.clip(chw.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype(np.uint8)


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


def panels(rec: dict, rows: list[dict]) -> dict[str, Tiles]:
    """One scene -> {"view<v>/<panel>": captioned tiles}: images and slots of view 0 and 1, view 0's attention."""
    shown = [row["slot"] for row in rows if row["role"] != "empty"]  # boxes of the slots that draw something
    out = {}
    for v in range(min(2, rec["rgb"].shape[0])):
        images = [
            (_rgb(rec["target"][v]), "input"),
            (_rgb(rec["rgb"][v]), "render"),
            (draw_boxes(_rgb(rec["fg_rgb"][v]), rec["box_uv"][v], shown), "foreground"),
            (_rgb(rec["bg_rgb"][v]), "background"),
        ]
        if rec["gt"] is not None:
            images.append((colorize(rec["gt"][v]), "GT mask"))
        images.append((colorize(rec["mask_idx"][v]), "render mask"))
        out[f"view{v}/images"] = images
        out[f"view{v}/slots"] = [(_rgb(rec["slot_rgb"][v, row["slot"] - 1]), _slot_caption(row)) for row in rows]
    attn = np.stack([upsample_labels(a, rec["mask_idx"].shape[1:]) for a in rec["attn"]])
    out["view0/attention"] = [(colorize(attn.argmax(0)), "attention mask")]
    return out


def scene_panels(rec: dict, rows: list[dict], prefix: str = "") -> dict[str, Tiles]:
    """panels, keyed "<prefix>scene####_view<v>/<panel>"."""
    return {f"{prefix}scene{rec['scene']:04d}_{key}": tiles for key, tiles in panels(rec, rows).items()}


def save_panels(tiles_by_key: dict[str, Tiles], scene_dir: str | Path) -> None:
    """panels -> <scene_dir>/<view>_<panel>_<i>_<caption>.png."""
    for key, tiles in tiles_by_key.items():
        for i, (image, caption) in enumerate(tiles):
            slug = re.sub(r"[^A-Za-z0-9.#]+", "_", caption).strip("_")
            save_png(Path(scene_dir) / f"{key.replace('/', '_')}_{i:02d}_{slug}.png", image)
