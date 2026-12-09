"""Multi-view scenes in a flat directory (uORF format): ``*sc0000*.png``
with ``_RT.txt`` (cam2world), optional ``_intrinsics.txt`` and ``_mask.png``."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

__all__ = ["MultiViewScenes"]

_SCENE_RE = re.compile(r"sc(\d+)")
_NUM_RE = re.compile(r"(\d+)")

# Auxiliary PNGs (not views).
_AUX_SUFFIXES = (
    "_mask.png",
    "_mask_for_moving.png",
    "_moved.png",
    "_changed.png",
    "_mask_for_bg.png",
    "_mask_for_providing_bg.png",
    "_providing_bg.png",
)


def _natural_key(path: Path) -> list[tuple[int, str | int]]:
    """Sort key: digit runs compared as numbers (img2 before img10)."""
    return [(1, int(part)) if part.isdigit() else (0, part.lower()) for part in _NUM_RE.split(path.name)]


def scene_files(root: str | Path) -> dict[int, list[Path]]:
    """scene id -> its view PNGs, in natural order."""
    scenes: dict[int, list[Path]] = {}
    for path in sorted(Path(root).glob("*.png"), key=_natural_key):
        if path.name.endswith(_AUX_SUFFIXES):
            continue
        match = _SCENE_RE.search(path.name)
        if match is not None:
            scenes.setdefault(int(match.group(1)), []).append(path)
    return scenes


def _sidecar(view: Path, suffix: str) -> Path:
    """A view PNG's companion file, e.g. _RT.txt."""
    return view.with_name(view.stem + suffix)


def _load_pose(view: Path) -> torch.Tensor:
    """The view's _RT.txt -> cam2world (4, 4)."""
    path = _sidecar(view, "_RT.txt")
    if not path.is_file():
        raise FileNotFoundError(f"missing camera pose: {path}")
    return torch.from_numpy(np.loadtxt(path, dtype=np.float32))


def _load_rgb(path: Path, size: tuple[int, int]) -> torch.Tensor:
    """PNG -> (3, H, W) in [0, 1], resized to size (H, W)."""
    image = Image.open(path).convert("RGB")
    image = image.resize((size[1], size[0]), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def load_intrinsics(path: Path, size: tuple[int, int]) -> torch.Tensor:
    """_intrinsics.txt -> K (3, 3) in pixels of the (H, W) image, centres at integers.
    Read as normalised device coordinates: focal and principal point in half image sizes, the
    principal point relative to the centre, +x right, +y down (to be checked on the data)."""
    k = np.loadtxt(path, dtype=np.float32)
    h, w = size
    out = np.eye(3, dtype=np.float32)
    out[0, 0], out[1, 1] = k[0, 0] * w / 2, k[1, 1] * h / 2
    out[0, 2], out[1, 2] = (w - 1) / 2 + k[0, 2] * w / 2, (h - 1) / 2 + k[1, 2] * h / 2
    return torch.from_numpy(out)


def _load_mask(path: Path, size: tuple[int, int]) -> torch.Tensor:
    """Mask PNG -> (H, W) labels; the most frequent grey is background (0)."""
    mask = Image.open(path).convert("L").resize((size[1], size[0]), Image.NEAREST)
    gray = np.asarray(mask, dtype=np.int64)
    values, labels, counts = np.unique(gray, return_inverse=True, return_counts=True)
    labels = labels.reshape(gray.shape) + 1
    labels[gray == values[counts.argmax()]] = 0
    return torch.from_numpy(labels)


class MultiViewScenes(Dataset):
    """Item: scene, images (V, 3, H, W), cam2world (V, 4, 4), intrinsics (V, 3, 3) (a view's
    _intrinsics.txt, else default_intrinsics), masks (V, H, W) when load_masks and every view
    has one."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        image_size: int,
        default_intrinsics: torch.Tensor,
        n_views: int,
        val_fraction: float,
        seed: int,
        load_masks: bool,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset root not found: {self.root}")

        self.image_size = (image_size, image_size)
        self.default_intrinsics = default_intrinsics
        self.n_views = n_views
        self.load_masks = load_masks

        scenes = scene_files(self.root)
        if not scenes:
            raise RuntimeError(
                f"no scenes found in {self.root}. Expected files such as "
                "'00000_sc0000_img0.png' and '00000_sc0000_img0_RT.txt'."
            )

        all_ids = sorted(scenes)
        train_ids, val_ids = self._split_ids(all_ids, val_fraction, seed)
        self.scenes = scenes
        self.scene_ids = {"train": train_ids, "val": val_ids, "test": all_ids}[split]

    @staticmethod
    def _split_ids(ids: list[int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
        """Scene ids -> train ids, val ids (a seeded random val_fraction of them, at least one each)."""
        if len(ids) < 2 or val_fraction <= 0:
            return list(ids), []
        shuffled = list(ids)
        random.Random(seed).shuffle(shuffled)
        n_val = min(max(1, round(len(ids) * val_fraction)), len(ids) - 1)
        return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])

    def __len__(self) -> int:
        return len(self.scene_ids)

    def _intrinsics(self, view: Path) -> torch.Tensor:
        """The view's _intrinsics.txt as K (3, 3), else the default K."""
        path = _sidecar(view, "_intrinsics.txt")
        return load_intrinsics(path, self.image_size) if path.is_file() else self.default_intrinsics

    def __getitem__(self, index: int) -> dict:
        scene = self.scene_ids[index]
        paths = self.scenes[scene]
        if self.n_views > 0:
            paths = paths[: self.n_views]

        item = {
            "scene": scene,
            "images": torch.stack([_load_rgb(path, self.image_size) for path in paths]),
            "cam2world": torch.stack([_load_pose(path) for path in paths]),
            "intrinsics": torch.stack([self._intrinsics(path) for path in paths]),
        }
        mask_paths = [_sidecar(path, "_mask.png") for path in paths]
        if self.load_masks and all(path.is_file() for path in mask_paths):
            item["masks"] = torch.stack([_load_mask(path, self.image_size) for path in mask_paths])
        return item
