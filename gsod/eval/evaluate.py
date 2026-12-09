"""Evaluation over a split: metrics, per-scene rows, slot table, images.

Metrics (nan without GT masks), averaged per scene:
    seg     ari, fg_ari (2D, input view), nv_ari (3D, novel views)  [uORF]
    recon   psnr, ssim, lpips (novel views; lpips: AlexNet)
    diag    attn_fg_ari        attention argmax (background included) vs GT
            obj_recall         GT objects with an owning slot
            n_duplicate        objects split over slots
            fg_on_bg           GT background drawn by object slots

Slot roles: object, duplicate, haze (on background), empty, draws (no GT).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gsod.configs import config_for, run_config, split_root
from gsod.data_loader import MultiViewScenes, make_dataset
from gsod.eval.metrics import ari, fg_ari, psnr, upsample_labels
from gsod.eval.visualize import Tiles, scene_images
from gsod.model import load_model
from gsod.model.gsod import GSODModel
from gsod.model.losses import ssim
from gsod.structures import ModelOutput

SEGMENTATION_KEYS = ("ari", "fg_ari", "nv_ari")
RECONSTRUCTION_KEYS = ("psnr", "ssim", "lpips")
DIAGNOSTIC_KEYS = (
    "attn_fg_ari",
    "obj_recall",
    "n_duplicate",
    "fg_on_bg",
)
METRIC_KEYS = SEGMENTATION_KEYS + RECONSTRUCTION_KEYS + DIAGNOSTIC_KEYS

SLOT_COLUMNS = (
    "scene",
    "slot",
    "role",
    "gt_object",
    "iou",
    "occupancy",
    "extent_x",
    "extent_y",
    "extent_z",
)
# Share of a GT object's pixels one object slot must own for it to be found.
OBJECT_FOUND = 0.5
# Share of a slot's view-0 pixels on GT objects for it to be an object (else haze).
ON_OBJECTS = 0.5
# An object slot owning fewer view-0 pixels than this draws nothing.
MIN_SLOT_PIXELS = 20

NAN = float("nan")
_LPIPS = {}


def _lpips(device: torch.device):
    """The LPIPS (AlexNet) network on device, loaded once; needs `pip install lpips`."""
    if device not in _LPIPS:
        import lpips

        _LPIPS[device] = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _LPIPS[device]


def load_run(
    dataset_mode: str,
    checkpoint: str | Path,
    suffix: str,
    split: str,
    data: str | None,
    device: torch.device,
    load_masks: bool = False,
) -> tuple[GSODModel, MultiViewScenes]:
    """A run's model (its config.json's model fields) with its saved weights, and the split's dataset."""
    cfg = run_config(config_for(dataset_mode), Path(checkpoint))
    model = load_model(cfg, checkpoint, suffix, device)
    return model, make_dataset(cfg, split_root(cfg, split, data), split, load_masks=load_masks)


@dataclass
class Evaluation:
    metrics: dict[str, float]
    per_scene: list[dict]
    slots: list[dict]
    images: dict[str, Tiles]


@torch.no_grad()
def evaluate(model: GSODModel, dataset, device: torch.device, n_images: int = 0) -> Evaluation:
    """Every scene once; images of the first n_images."""
    was_training = model.training
    model.eval()

    def score(i: int) -> tuple[list[dict], dict, dict[str, Tiles]]:
        """Scene i -> its slot rows, metrics row, images (none past n_images)."""
        rec = collect(model, dataset[i], device)
        if rec["scene"] < 0:
            rec["scene"] = i
        rows = slot_table(rec)
        images = scene_images(rec, rows) if i < n_images else {}
        return rows, {"index": i, "scene": rec["scene"], **scene_metrics(rec, rows)}, images

    scored = [score(i) for i in range(len(dataset))]
    per_scene = [scene for _, scene, _ in scored]
    out = Evaluation(
        metrics={key: _nanmean([s[key] for s in per_scene]) for key in METRIC_KEYS},
        per_scene=per_scene,
        slots=[row for rows, _, _ in scored for row in rows],
        images={key: tiles for _, _, images in scored for key, tiles in images.items()},
    )
    model.train(was_training)
    return out


@torch.no_grad()
def forward_item(model: GSODModel, item: dict, device: torch.device) -> ModelOutput:
    """One dataset item (one scene) through the model, as a batch of one."""
    images, cams, ks = (item[key].to(device)[None] for key in ("images", "cam2world", "intrinsics"))
    return model(images, cams, ks)


@torch.no_grad()
def collect(model: GSODModel, item: dict, device: torch.device) -> dict:
    """One forward pass, as numpy."""
    images = item["images"].to(device)
    result = forward_item(model, item, device)
    render, box, frame = result.render.map(lambda v: v[0]), result.box, result.frame
    rgb = render.rgb.clamp(0, 1)
    n_views = images.shape[0]
    novel_ssim = [float(ssim(rgb[v : v + 1], images[v : v + 1])) for v in range(1, n_views)]
    novel_lpips = NAN
    if n_views > 1:  # inputs in [-1, 1]
        novel_lpips = float(_lpips(images.device)(2 * rgb[1:] - 1, 2 * images[1:] - 1).mean())

    def np_(x):
        return x.detach().float().cpu().numpy()

    side = model.input_size
    gt = item.get("masks")
    attn = np_(result.attn[0])
    count = attn[1:].sum(-1)
    occupancy = (attn[1:] ** 2).sum(-1) / np.maximum(count, 1e-8)
    return {
        "scene": int(item.get("scene", -1)),
        "target": np_(images),
        "rgb": np_(rgb),
        "fg_rgb": np_(render.fg_rgb.clamp(0, 1)),
        "rgb_pre": np_(result.rgb_aux[0, 0].clamp(0, 1)),  # the sketch
        "bg_rgb": np_(render.bg_rgb.clamp(0, 1)),
        "slot_rgb": np_(render.slot_rgb.clamp(0, 1)),  # (V, K-1, 3, H, W)
        "alpha": np_(render.slot_alpha),  # (V, K, H, W), 0 = uncovered
        "mask_idx": render.mask_idx.cpu().numpy(),  # (V, H, W)
        "attn": attn.reshape(-1, side, side),  # (K, s, s), row 0 = background
        "occupancy": occupancy,
        "extent": np_(box.per_scene(box.extent)[0]),  # (K-1, 3)
        "box": np_(box.world_corners(frame)[0]),  # (K-1, 8, 3) world
        "anchor_init": np_(box.world_anchor_init(frame)[0]),  # (K-1, 3) world
        "cam2world": item["cam2world"].float().numpy(),  # (V, 4, 4)
        "intrinsics": item["intrinsics"].float().numpy(),  # (V, 3, 3)
        "ssim": _nanmean(novel_ssim),
        "lpips": novel_lpips,
        "gt": None if gt is None else gt.cpu().numpy().astype(np.int64),
    }


def scene_metrics(rec: dict, rows: list[dict]) -> dict[str, float]:
    """METRIC_KEYS of one scene."""
    out = dict.fromkeys(METRIC_KEYS, NAN)
    if rec["rgb"].shape[0] > 1:
        out["psnr"] = psnr(float(np.mean((rec["rgb"][1:] - rec["target"][1:]) ** 2)))
        out["ssim"] = rec["ssim"]
        out["lpips"] = rec["lpips"]
    gt = rec["gt"]
    if gt is None:
        return out
    mask = rec["mask_idx"]
    size = mask.shape[1:]
    attn = np.stack([upsample_labels(a, size) for a in rec["attn"]])
    bg = gt[0] == 0
    roles = [row["role"] for row in rows]
    out.update(
        {
            "ari": ari(gt[0], mask[0]),
            "fg_ari": fg_ari(gt[0], mask[0]),
            "nv_ari": _nanmean([ari(gt[v], mask[v]) for v in range(1, gt.shape[0])]),
            # Background row included, as in the rendered mask.
            "attn_fg_ari": fg_ari(gt[0], attn.argmax(0)),
            "obj_recall": object_recall(gt[0], mask[0]),
            "n_duplicate": float(roles.count("duplicate")),
            "fg_on_bg": float(1.0 - rec["alpha"][0, 0][bg].mean()) if bg.any() else NAN,
        }
    )
    return out


def slot_table(rec: dict) -> list[dict]:
    """One row per object slot k = 1..K-1 (columns SLOT_COLUMNS)."""
    gt = rec["gt"]
    mask0 = rec["mask_idx"][0]
    rows = []
    for k in range(1, rec["occupancy"].shape[0] + 1):
        pixels = mask0 == k
        row = {
            "scene": rec["scene"],
            "slot": k,
            "role": "empty",
            "gt_object": -1,
            "iou": NAN,
            "occupancy": float(rec["occupancy"][k - 1]),
            "extent_x": float(rec["extent"][k - 1, 0]),
            "extent_y": float(rec["extent"][k - 1, 1]),
            "extent_z": float(rec["extent"][k - 1, 2]),
        }
        if pixels.sum() >= MIN_SLOT_PIXELS:
            row["role"] = "draws"
            if gt is not None:
                labels = gt[0][pixels]
                if (labels > 0).mean() >= ON_OBJECTS:
                    obj = int(np.bincount(labels[labels > 0]).argmax())
                    target = gt[0] == obj
                    row["gt_object"] = obj
                    row["iou"] = float((pixels & target).sum() / (pixels | target).sum())
                    row["role"] = "object"
                else:
                    row["role"] = "haze"
        rows.append(row)
    # Of several slots on the same GT object, all but the best are duplicates.
    best: dict[int, dict] = {}
    for row in rows:
        if row["role"] != "object":
            continue
        other = best.get(row["gt_object"])
        if other is None or row["iou"] > other["iou"]:
            if other is not None:
                other["role"] = "duplicate"
            best[row["gt_object"]] = row
        else:
            row["role"] = "duplicate"
    return rows


def object_recall(gt: np.ndarray, labels: np.ndarray) -> float:
    """Share of GT objects one slot owns >= OBJECT_FOUND of."""

    def found(o: int) -> bool:
        own = labels[(gt == o) & (labels > 0)]
        return (np.bincount(own).max() if own.size else 0) >= OBJECT_FOUND * (gt == o).sum()

    objects = [o for o in np.unique(gt) if o != 0]
    return float(np.mean([found(o) for o in objects])) if objects else NAN


def _nanmean(values) -> float:
    values = [float(x) for x in values if not np.isnan(x)]
    return float(np.mean(values)) if values else NAN
