"""Base configuration; dataset profiles (datasets.py) override it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

RUNS_ROOT = Path("checkpoints")  # a run: RUNS_ROOT/<dataset_mode>_<YYYYmmdd_HHMMSS>


@dataclass
class LossConfig:
    """Every view."""

    recon: float = 1.0  # MSE, images in [-1, 1]
    ssim: float = 0.2  # 1 - SSIM
    late_start: float = 0.3  # box, opacity, entropy, adv and match from this fraction of training on
    box: float = 0.005  # mean box half size (keeps boxes tight)
    opacity: float = 0.01  # mean object opacity, refine and grid (only what the views need stays opaque)
    entropy: float = 0.01  # binary entropy of each pixel's object weight (all object or all background)
    adv: float = 0.03  # non-saturating GAN, renders vs images, for the decoders alone; 0 = no discriminator
    match: float = 0.3  # L1 between the discriminator's features of a render and its image, decoders alone
    r1: float = 10.0  # R1 penalty on the discriminator at the images (every R1_EVERY steps, in train.py)


@dataclass
class BaseConfig:
    # --- model
    input_size: int = 64  # encoder input side
    z_dim: int = 64
    num_slots: int = 6  # background + K-1 objects
    attn_iter: int = 3
    gaussians_per_slot: int = 128  # sketch / refine; then GRID_SIDE^3 grid Gaussians
    decoder_hidden_dim: int = 128
    near: float = 0.1

    # --- optimisation (ramps as fractions of training)
    epochs: int = 100
    batch_scenes: int = 4  # scenes per step
    lr: float = 3e-4  # warm-up, then cosine to lr_final * lr
    lr_warmup: float = 0.06
    lr_final: float = 0.02
    grad_clip: float = 1.0  # 0 = off
    seed: int = 0
    log_every: int = 100  # steps
    eval_every: int = 5
    num_workers: int = 4
    loss: LossConfig = field(default_factory=LossConfig)

    # --- data (dataset_mode, data_root, test_root: set by the dataset profile)
    dataset_mode: str = ""
    dataset_image_size: int = 128  # square
    dataset_focal_ratio: tuple[float, float] = (350.0 / 320.0, 350.0 / 240.0)  # fx / W, fy / H
    n_views: int = 4
    val_fraction: float = 0.1
    train_scenes: int | None = None  # quick runs: first N scenes
    val_scenes: int | None = None
    monitor_scenes: int = 50  # test scenes scored during training
    data_root: str = ""
    test_root: str | None = None
    out_dir: str = ""  # default: a new run under RUNS_ROOT

    def __post_init__(self) -> None:
        if not self.out_dir:
            self.out_dir = str(RUNS_ROOT / f"{self.dataset_mode}_{datetime.now():%Y%m%d_%H%M%S}")


def latest_run_dir(dataset_mode: str) -> str | None:
    """The profile's run with a latest checkpoint written last, if any."""
    runs = [run for run in RUNS_ROOT.glob(f"{dataset_mode}_*") if any(run.glob("latest_net_*.pth"))]
    return str(max(runs, key=lambda run: (run.stat().st_mtime, run.name))) if runs else None
