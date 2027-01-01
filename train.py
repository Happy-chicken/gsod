#!/usr/bin/env python
"""Train the GS slot model (Lightning, W&B). batch_scenes scenes per step.

    python train.py --dataset clevr567 [--data ROOT] [--out DIR] [--resume latest]

Everything else (epochs, lr, model sizes, loss weights, scene subsets) is set in gsod/configs.

recon/psnr (val), its best in the run's summary; monitor (test scenes with GT) gives seg/*, diag/*.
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

from gsod.configs import DATASETS, BaseConfig, config_for, latest_run_dir
from gsod.data_loader import first_scenes, make_dataset
from gsod.eval.evaluate import evaluate
from gsod.eval.report import WANDB_PROJECT, grouped_metrics, wandb_media
from gsod.model import build_model
from gsod.model.discriminator import Discriminator
from gsod.model.gsod import GSODModel
from gsod.model.losses import GSODLoss, critic_loss, r1_penalty
from gsod.utils.io import load_networks, save_networks
from gsod.utils.schedule import cosine

IMAGE_SCENES = 4
CRITIC_LR = 1e-3  # the discriminator's Adam, no schedule
CRITIC_BETAS = (0.0, 0.9)
R1_EVERY = 32  # R1 every R1_EVERY steps, its own step, weight r1 unscaled


class GSODTraining(L.LightningModule):
    """View 0 is a random view of the scene; the others are novel views. With adv > 0, each step first trains
    the discriminator on that step's renders, then the model."""

    def __init__(
        self,
        model: GSODModel,
        cfg: BaseConfig,
        val_set,
        monitor_set,
        steps_per_epoch: int,
        *,
        resume: str | None = None,
        start_epoch: int = 0,
        best_psnr: float = float("-inf"),
    ):
        super().__init__()
        self.automatic_optimization = False  # two optimizers with a discriminator; clipping by hand
        self.model = model
        self.cfg = cfg
        self.critic = Discriminator() if cfg.loss.adv > 0 else None
        self.criterion = GSODLoss(cfg.loss, self.critic)
        self.val_set = val_set
        self.monitor_set = monitor_set
        self.steps_per_epoch = steps_per_epoch
        self.out = Path(cfg.out_dir)
        self.resume = resume
        self.start_epoch = start_epoch
        self.best_psnr = best_psnr
        self.rng = random.Random(cfg.seed)

    @property
    def epoch(self) -> int:
        """Epochs done, counting those before a resume."""
        return self.start_epoch + self.current_epoch

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        start = self.start_epoch * self.steps_per_epoch
        schedule = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda i: _lr_factor(self.cfg, (start + i + 1) / self.steps_per_epoch),
        )
        opts = [opt]
        if self.critic is not None:
            opts.append(torch.optim.Adam(self.critic.parameters(), lr=CRITIC_LR, betas=CRITIC_BETAS))
        return opts, [{"scheduler": schedule, "interval": "step"}]

    def _critics(self) -> dict[str, torch.nn.Module]:
        """The networks outside the model (checkpoint files): the discriminator, if any."""
        return {} if self.critic is None else {"Discriminator": self.critic}

    def on_fit_start(self) -> None:
        if self.resume is not None:
            load_networks(self.out, self.resume, self._critics(), self.trainer.optimizers, device=self.device)

    def on_train_start(self) -> None:
        if self.resume is None:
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
        step = self.epoch * self.steps_per_epoch + batch_idx
        self.model.slot_attention.anneal(step * self.cfg.batch_scenes)
        outputs = self.model(images, cams, ks)
        progress = step / (self.cfg.epochs * self.steps_per_epoch)
        opt, *critic_opt = self.optimizers() if self.critic is not None else [self.optimizers()]
        if critic_opt and progress >= self.cfg.loss.late_start:
            # The plain optimizer: global_step counts the model's steps only.
            self._critic_step(critic_opt[0].optimizer, images.flatten(0, 1), outputs.rendered.rgb.flatten(0, 1), step)
        loss, realism, terms = self.criterion(outputs, images, progress)
        for name, value in terms.items():
            self.log(f"train/{name}", value, prog_bar=name == "recon", batch_size=1)
        opt.zero_grad()
        if realism is not None:  # the decoders alone: the slots keep their objects
            decoders = [*self.model.obj_decoder.parameters(), *self.model.bg_decoder.parameters()]
            self.manual_backward(realism, inputs=decoders, retain_graph=True)
        self.manual_backward(loss)
        # Clip the model's gradients; log the norm before clipping (one GPU op, no sync).
        max_norm = self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf")
        self.log("train/grad_norm", torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm), batch_size=1)
        opt.step()
        self.lr_schedulers().step()

    def _critic_step(self, opt: torch.optim.Optimizer, real: torch.Tensor, fake: torch.Tensor, step: int) -> None:
        """One discriminator step on images and renders (N, 3, H, W); every R1_EVERY steps an R1 step too."""
        loss = critic_loss(self.critic, real, fake)
        self.log("train/critic", loss.detach(), batch_size=1)
        opt.zero_grad()
        self.manual_backward(loss)
        opt.step()
        if step % R1_EVERY == 0:
            r1 = r1_penalty(self.critic, real)
            self.log("train/r1", r1.detach(), batch_size=1)
            opt.zero_grad()
            self.manual_backward(self.cfg.loss.r1 * r1)
            opt.step()

    def on_train_epoch_end(self) -> None:
        epoch = self.epoch + 1  # this epoch is done
        if epoch % self.cfg.eval_every == 0:
            self._validate(epoch)

    def _validate(self, epoch: int) -> None:
        """val: recon (the best psnr in the summary); monitor: seg, diag, slot table, panels."""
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
        psnr = val.metrics["psnr"]
        if psnr > self.best_psnr:
            self.best_psnr = psnr
            summary = self.logger.experiment.summary
            summary["best_psnr"] = self.best_psnr
            summary["best_epoch"] = epoch

    def on_train_end(self) -> None:
        """The run's one checkpoint, "latest"; its epoch: epochs done (where --resume starts)."""
        save_networks(self.out, "latest", {**self.model.networks(), **self._critics()}, self.trainer.optimizers)
        state = {"epoch": self.epoch, "best_psnr": self.best_psnr}
        (self.out / "latest_state.json").write_text(json.dumps(state))
        print(f"done, wrote {self.out}/latest_*.pth")


def _lr_factor(cfg: BaseConfig, epoch: float) -> float:
    """Linear warm-up, then cosine decay to cfg.lr_final."""
    warm = max(cfg.lr_warmup * cfg.epochs, 1e-8)
    if epoch < warm:
        return epoch / warm
    return cosine((epoch - warm) / max(cfg.epochs - warm, 1e-8), 1.0, cfg.lr_final)


def _has_masks(dataset) -> bool:
    return bool(len(dataset)) and dataset[0].get("masks") is not None


def train(model: GSODModel, cfg: BaseConfig, *, resume: str | None = None) -> None:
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

    start_epoch, best_psnr = 0, float("-inf")
    if resume is not None:
        # Optimizer state is loaded in on_fit_start.
        load_networks(out, resume, model.networks(), device="cpu")
        state = json.loads((out / f"{resume}_state.json").read_text())
        start_epoch, best_psnr = state["epoch"], state["best_psnr"]
        print(f"resuming from {out} suffix={resume} after epoch {start_epoch}")
    module = GSODTraining(
        model,
        cfg,
        val_set,
        monitor_set,
        len(loader),
        resume=resume,
        start_epoch=start_epoch,
        best_psnr=best_psnr,
    )
    if module.critic is not None:
        module.critic.compile()  # as the model's networks (main)

    logger = WandbLogger(project=WANDB_PROJECT, name=out.name, save_dir=str(out), config=asdict(cfg))
    for counter in ("trainer/global_step", "epoch"):
        logger.experiment.define_metric(counter, hidden=True)
    # Evaluation curves against epochs (comparable across batch_scenes).
    for group in ("recon", "seg", "diag"):
        logger.experiment.define_metric(f"{group}/*", step_metric="epoch")
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=cfg.epochs - start_epoch,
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
    parser.add_argument("--resume", default=None, help="checkpoint suffix, e.g. latest")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config_for(args.dataset)
    if args.resume is not None and args.out is None:
        latest = latest_run_dir(args.dataset)
        if latest is None:
            raise FileNotFoundError("--resume needs --out or an existing timestamped run")
        cfg = replace(cfg, out_dir=latest)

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
    train(model, cfg, resume=args.resume)


if __name__ == "__main__":
    main()
