"""Where results go: W&B (metrics as recon/*, seg/*, diag/*, the slot table, panels) and PNGs on disk."""

from __future__ import annotations

import re
from pathlib import Path

from gsod.eval.evaluate import (
    DIAGNOSTIC_KEYS,
    RECONSTRUCTION_KEYS,
    SEGMENTATION_KEYS,
    Evaluation,
)
from gsod.eval.visualize import Panels
from gsod.utils.io import save_png

WANDB_PROJECT = "gsod"
METRIC_GROUPS = {"recon": RECONSTRUCTION_KEYS, "seg": SEGMENTATION_KEYS, "diag": DIAGNOSTIC_KEYS}


def grouped_metrics(metrics: dict[str, float], groups: tuple[str, ...] = tuple(METRIC_GROUPS)) -> dict[str, float]:
    """Metrics -> {"<group>/<key>": value} for the given groups."""
    return {f"{group}/{key}": metrics[key] for group in groups for key in METRIC_GROUPS[group]}


def wandb_panels(by_scene: dict[int, Panels], prefix: str = "") -> dict:
    """Each scene's panels -> W&B Images keyed "<prefix>scene####_view<v>/<panel>"."""
    import wandb

    return {
        f"{prefix}scene{scene:04d}_{key}": [wandb.Image(image, caption=caption) for image, caption in tiles]
        for scene, panels in by_scene.items()
        for key, tiles in panels.items()
    }


def wandb_media(result: Evaluation) -> dict:
    """result's slot table and panels -> W&B Table and Images, keyed as logged."""
    import wandb

    rows = result.slots
    columns = list(rows[0]) if rows else []
    table = wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])
    return {"slots/table": table, **wandb_panels(result.panels)}


def save_panels(panels: Panels, scene_dir: str | Path) -> None:
    """One scene's panels -> <scene_dir>/<view>_<panel>_<i>_<caption>.png."""
    for key, tiles in panels.items():
        for i, (image, caption) in enumerate(tiles):
            slug = re.sub(r"[^A-Za-z0-9.#]+", "_", caption).strip("_")
            save_png(Path(scene_dir) / f"{key.replace('/', '_')}_{i:02d}_{slug}.png", image)
