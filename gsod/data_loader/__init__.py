"""Datasets: multi-view scenes in flat directories (uORF format: CLEVR-567,
Room-*), one item per scene."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from gsod.configs import BaseConfig
from gsod.data_loader.multiview import MultiViewScenes

__all__ = ["MultiViewScenes", "first_scenes", "make_dataset"]


def _default_intrinsics(size: tuple[int, int], focal_ratio) -> torch.Tensor:
    """Image (H, W), focal ratio (fx / W, fy / H) -> K (3, 3), principal point at the centre."""
    h, w = size
    return torch.tensor(
        [[focal_ratio[0] * w, 0.0, (w - 1) / 2], [0.0, focal_ratio[1] * h, (h - 1) / 2], [0.0, 0.0, 1.0]]
    )


def first_scenes(dataset: Dataset, n: int | None) -> Dataset:
    """The first n scenes (all if n is None)."""
    if n is None or n >= len(dataset):
        return dataset
    return Subset(dataset, range(n))


def make_dataset(cfg: BaseConfig, root: str | Path, split: str, load_masks: bool = False) -> MultiViewScenes:
    """The split of the dataset at root, as the config profile describes it;
    load_masks: GT masks, for evaluation."""
    return MultiViewScenes(
        root,
        split,
        image_size=cfg.dataset_image_size,
        default_intrinsics=_default_intrinsics((cfg.dataset_image_size,) * 2, cfg.dataset_focal_ratio),
        n_views=cfg.n_views,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        load_masks=load_masks,
    )
