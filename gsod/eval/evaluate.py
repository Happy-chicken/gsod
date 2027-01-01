"""Evaluation over a split: metrics, per-scene rows, slot table, panels.

Metrics (nan without GT masks), averaged per scene:
    seg     ari, fg_ari (2D, input view), nv_ari (3D, novel views)
    recon   psnr, ssim, lpips (novel views; lpips: AlexNet)
    diag    attn_fg_ari        attention argmax (background included) vs GT
            obj_recall         GT objects with an owning slot
            n_duplicate        objects split over slots
            fg_on_bg           GT background drawn by object slots
            n_gaussians        Gaussians per slot that draws something
            n_effective        those of them that are effective (opacity above EFFECTIVE_OPACITY)
            effective_share    n_effective / n_gaussians, per slot
            mean_opacity       their mean opacity, effective or not
            codes_used         codes the drawing slots of the whole split use, mean over the blocks
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from gsod.eval.figures import Panels, panels
from gsod.eval.metrics import ari, fg_ari, psnr
from gsod.eval.scene import NAN, Scene
from gsod.model.gsod import GSODModel
from gsod.model.losses import ssim

SEGMENTATION_KEYS = ("ari", "fg_ari", "nv_ari")
RECONSTRUCTION_KEYS = ("psnr", "ssim", "lpips")
DIAGNOSTIC_KEYS = (
    "attn_fg_ari",
    "obj_recall",
    "n_duplicate",
    "fg_on_bg",
    "n_gaussians",
    "n_effective",
    "effective_share",
    "mean_opacity",
)
METRIC_KEYS = SEGMENTATION_KEYS + RECONSTRUCTION_KEYS + DIAGNOSTIC_KEYS

SPLIT_KEYS = ("codes_used",)  # of the whole split, not averaged per scene

# Share of a GT object's pixels one object slot must own for it to be found.
OBJECT_FOUND = 0.5
_LPIPS = {}


def _lpips(device: torch.device):
    """The LPIPS (AlexNet) network on device, loaded once; needs `pip install lpips`."""
    if device not in _LPIPS:
        import lpips

        _LPIPS[device] = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _LPIPS[device]


@dataclass
class Evaluation:
    metrics: dict[str, float] = field(default_factory=dict)
    per_scene: list[dict] = field(default_factory=list)
    slots: list[dict] = field(default_factory=list)
    panels: dict[int, Panels] = field(default_factory=dict)  # scene -> its panels


@torch.no_grad()
def evaluate(model: GSODModel, dataset, device: torch.device, n_panels: int = 0) -> Evaluation:
    """Every scene once; the panels of the first n_panels."""
    was_training = model.training
    model.eval()
    out = Evaluation()
    for i in range(len(dataset)):
        scene = Scene.run(model, dataset[i], device)
        out.slots.extend(scene.slots)
        out.per_scene.append({"index": i, "scene": scene.id, **scene_metrics(scene)})
        if i < n_panels:
            out.panels[scene.id] = panels(scene)
    out.metrics = {key: _nanmean([s[key] for s in out.per_scene]) for key in METRIC_KEYS}
    drawn = [row["codes"].split("-") for row in out.slots if row["role"] != "empty"]
    out.metrics["codes_used"] = _nanmean([len(set(block)) for block in zip(*drawn)])
    model.train(was_training)
    return out


@torch.no_grad()
def scene_metrics(scene: Scene) -> dict[str, float]:
    """METRIC_KEYS of one scene."""
    out = dict.fromkeys(METRIC_KEYS, NAN)
    if scene.n_views > 1:  # novel views
        rgb, target = scene.rgb[1:], scene.images[1:]
        out["psnr"] = psnr(float(((rgb - target) ** 2).mean()))
        out["ssim"] = _nanmean([float(ssim(rgb[v : v + 1], target[v : v + 1])) for v in range(len(rgb))])
        out["lpips"] = float(_lpips(rgb.device)(2 * rgb - 1, 2 * target - 1).mean())  # inputs in [-1, 1]
    drawn = [row for row in scene.slots if row["role"] != "empty"]
    out["n_gaussians"] = _nanmean([row["gaussians"] for row in drawn])
    out["n_effective"] = _nanmean([row["effective"] for row in drawn])
    out["effective_share"] = _nanmean([row["effective"] / max(row["gaussians"], 1) for row in drawn])
    out["mean_opacity"] = _nanmean([row["opacity"] for row in drawn])
    gt, mask = scene.gt, scene.mask
    if gt is None:
        return out
    bg = gt[0] == 0
    bg_weight = scene.parts.slot_alpha[0, 0, 0].cpu().numpy()  # view 0's background weight, uncovered included
    out.update(
        {
            "ari": ari(gt[0], mask[0]),
            "fg_ari": fg_ari(gt[0], mask[0]),
            "nv_ari": _nanmean([ari(gt[v], mask[v]) for v in range(1, gt.shape[0])]),
            # Background row included, as in the rendered mask.
            "attn_fg_ari": fg_ari(gt[0], scene.attn_mask),
            "obj_recall": object_recall(gt[0], mask[0]),
            "n_duplicate": float([row["role"] for row in scene.slots].count("duplicate")),
            "fg_on_bg": float(1.0 - bg_weight[bg].mean()) if bg.any() else NAN,
        }
    )
    return out


def object_recall(gt: np.ndarray, labels: np.ndarray) -> float:
    """Share of GT objects one slot owns >= OBJECT_FOUND of."""
    found = []
    for o in np.unique(gt[gt > 0]):
        own = labels[gt == o]
        own = own[own > 0]
        best = np.bincount(own).max() if own.size else 0
        found.append(best >= OBJECT_FOUND * (gt == o).sum())
    return float(np.mean(found)) if found else NAN


def _nanmean(values) -> float:
    values = [float(x) for x in values if not np.isnan(x)]
    return float(np.mean(values)) if values else NAN
