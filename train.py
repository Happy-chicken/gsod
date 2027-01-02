#!/usr/bin/env python
"""Train the GS slot model (Lightning, W&B). batch_scenes scenes per step.

    python train.py --dataset clevr567 [--data ROOT] [--out DIR]

Everything else (epochs, lr, model sizes, loss weights, scene subsets) is set in gsod/configs.

recon/* (val); monitor (test scenes with GT) gives seg/*, diag/*.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import lightning as L
import torch
import torch._dynamo.config
import torch._inductor.config
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from gsod.configs import DATASETS, BaseConfig, config_for
from gsod.data_loader import first_scenes, make_dataset
from gsod.eval.evaluate import evaluate
from gsod.eval.report import WANDB_PROJECT, grouped_metrics, wandb_media
from gsod.model import build_model
from gsod.model.gsod import GSODModel
from gsod.model.losses import GSODLoss
from gsod.utils.io import save_networks
from gsod.utils.schedule import cosine

IMAGE_SCENES = 4


class GSODTraining(L.LightningModule):
    """View 0 is a random view of the scene; the others are novel views."""

    def __init__(
        self,
        model: GSODModel,
        cfg: BaseConfig,
        val_set,
        monitor_set,
        steps_per_epoch: int,
    ):
        super().__init__()
        self.automatic_optimization = False  # clipping by hand, to log the norm
        self.model = model
        self.cfg = cfg
        self.criterion = GSODLoss(cfg.loss)
        self.val_set = val_set
        self.monitor_set = monitor_set
        self.steps_per_epoch = steps_per_epoch
        self.out = Path(cfg.out_dir)
        self.rng = random.Random(cfg.seed)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda i: _lr_factor(self.cfg, (i + 1) / self.steps_per_epoch),
        )
        return [opt], [{"scheduler": schedule, "interval": "step"}]

    def on_train_start(self) -> None:
        self._validate(0)  # the untrained model, as a baseline

    def _shuffle_views(self, *views: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Per-view tensors (B, V, ...) -> the same, each scene's view 0 a random view, the others shuffled."""
        b, n_views = views[0].shape[:2]
        orders = []
        for _ in range(b):
            ref = self.rng.randrange(n_views)
            others = [i for i in range(n_views) if i != ref]
            self.rng.shuffle(others)
            orders.append([ref, *others])
        orders = torch.tensor(orders, device=views[0].device)  # (B, V)
        scenes = torch.arange(b, device=views[0].device)[:, None]
        return tuple(x[scenes, orders] for x in views)

    def training_step(self, item: dict, batch_idx: int) -> None:
        images, cams, ks = self._shuffle_views(item["images"], item["cam2world"], item["intrinsics"])
        # Batches seen. Noise annealed by scenes seen.
        step = self.current_epoch * self.steps_per_epoch + batch_idx
        self.model.slot_attention.anneal(step * self.cfg.batch_scenes)
        progress = step / (self.cfg.epochs * self.steps_per_epoch)
        self.model.codebook.on = progress >= self.cfg.loss.late_start
        outputs = self.model(images, cams, ks)
        loss, terms = self.criterion(outputs, images, progress)
        for name, value in terms.items():
            self.log(f"train/{name}", value, prog_bar=name == "recon", batch_size=1)
        opt = self.optimizers()
        opt.zero_grad()
        self.manual_backward(loss)
        # Clip the model's gradients; log the norm before clipping (one GPU op, no sync).
        max_norm = self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf")
        self.log("train/grad_norm", torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm), batch_size=1)
        opt.step()
        self.lr_schedulers().step()

    def on_train_epoch_end(self) -> None:
        epoch = self.current_epoch + 1  # this epoch is done
        if epoch % self.cfg.eval_every == 0:
            self._validate(epoch)

    def _validate(self, epoch: int) -> None:
        """val: recon; monitor: seg, diag, slot table, panels."""
        if not len(self.val_set):
            return
        monitor = evaluate(self.model, self.monitor_set, self.device, IMAGE_SCENES)
        val = monitor if self.monitor_set is self.val_set else evaluate(self.model, self.val_set, self.device)
        self.logger.log_metrics(
            {
                **grouped_metrics(val.metrics, ("recon",)),
                **grouped_metrics(monitor.metrics, ("seg", "diag")),
                **wandb_media(monitor),
                "epoch": epoch,
            },
            step=self.global_step,
        )

    def on_train_end(self) -> None:
        """The run's one checkpoint, "latest": the model's networks."""
        save_networks(self.out, "latest", self.model.networks())
        print(f"done, wrote {self.out}/latest_*.pth")


def _lr_factor(cfg: BaseConfig, epoch: float) -> float:
    """Linear warm-up, then cosine decay to cfg.lr_final."""
    warm = max(cfg.lr_warmup * cfg.epochs, 1e-8)
    if epoch < warm:
        return epoch / warm
    return cosine((epoch - warm) / max(cfg.epochs - warm, 1e-8), 1.0, cfg.lr_final)


def _has_masks(dataset) -> bool:
    return bool(len(dataset)) and dataset[0].get("masks") is not None


def train(model: GSODModel, cfg: BaseConfig) -> None:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_set = first_scenes(make_dataset(cfg, cfg.data_root, "train"), cfg.train_scenes)
    val_set = first_scenes(make_dataset(cfg, cfg.data_root, "val", load_masks=True), cfg.val_scenes)
    monitor_set, monitor_root = val_set, f"{cfg.data_root} (val)"
    if cfg.test_root:
        monitor_set = first_scenes(make_dataset(cfg, cfg.test_root, "test", load_masks=True), cfg.monitor_scenes)
        monitor_root = f"{cfg.test_root} (test, first {len(monitor_set)})"
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"train: {cfg.data_root} ({len(train_set)} scenes)")
    print(f"val: {cfg.data_root} ({len(val_set)} scenes, GT masks: {_has_masks(val_set)})")
    print(f"monitor: {monitor_root} (GT masks: {_has_masks(monitor_set)})")
    loader = DataLoader(
        train_set,
        batch_size=cfg.batch_scenes,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    module = GSODTraining(model, cfg, val_set, monitor_set, len(loader))

    logger = WandbLogger(project=WANDB_PROJECT, name=out.name, save_dir=str(out), config=asdict(cfg))
    for counter in ("trainer/global_step", "epoch"):
        logger.experiment.define_metric(counter, hidden=True)
    # Evaluation curves against epochs (comparable across batch_scenes).
    for group in ("recon", "seg", "diag"):
        logger.experiment.define_metric(f"{group}/*", step_metric="epoch")
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=cfg.epochs,
        logger=logger,
        log_every_n_steps=cfg.log_every,
        enable_checkpointing=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        default_root_dir=str(out),
    )
    print(f"epochs={cfg.epochs} steps/epoch={len(loader)} ({cfg.batch_scenes} scenes each) out={out}")
    trainer.fit(module, loader)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--data", default=None, help="dataset root")
    parser.add_argument("--out", default=None, help="checkpoint directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config_for(args.dataset)
    if args.data is not None:
        cfg = replace(cfg, data_root=args.data)
    if args.out is not None:
        cfg = replace(cfg, out_dir=args.out)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but torch.cuda.is_available() is False")

    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")  # TF32 matmuls
    model = build_model(cfg)
    # Not the encoders (Inductor bug with replicate padding); random numbers as without compiling.
    torch._inductor.config.fallback_random = True
    # Room for every compiled variant (bg / object slots, train / eval, grad / no grad, batch sizes).
    torch._dynamo.config.cache_size_limit = 64
    for net in (model.slot_attention, model.obj_decoder, model.bg_decoder):
        net.compile()
    train(model, cfg)


if __name__ == "__main__":
    main()
