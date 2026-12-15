"""What train and test send to W&B: an Evaluation's metrics as recon/*, seg/*, diag/*, its slot table and panels."""

from __future__ import annotations

from gsod.eval.evaluate import (
    DIAGNOSTIC_KEYS,
    RECONSTRUCTION_KEYS,
    SEGMENTATION_KEYS,
    Evaluation,
)
from gsod.eval.visualize import Tiles

WANDB_PROJECT = "gsod"
METRIC_GROUPS = {"recon": RECONSTRUCTION_KEYS, "seg": SEGMENTATION_KEYS, "diag": DIAGNOSTIC_KEYS}


def grouped_metrics(metrics: dict[str, float], groups: tuple[str, ...] = tuple(METRIC_GROUPS)) -> dict[str, float]:
    """Metrics -> {"<group>/<key>": value} for the given groups."""
    return {f"{group}/{key}": metrics[key] for group in groups for key in METRIC_GROUPS[group]}


def wandb_media(result: Evaluation, extra_panels: dict[str, Tiles] | None = None) -> dict:
    """result's slot table and panels (and extra_panels) -> W&B Table and Images, keyed as logged."""
    import wandb

    rows = result.slots
    columns = list(rows[0]) if rows else []
    panels = result.images | (extra_panels or {})
    return {
        "slots/table": wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows]),
        **{key: [wandb.Image(image, caption=caption) for image, caption in tiles] for key, tiles in panels.items()},
    }
