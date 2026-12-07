"""Find the op whose backward first goes non-finite, on a checkpoint that already NaNs (anomaly detection):
    python -m gsod.eval.nan_probe --dataset room_diverse --checkpoint checkpoints/<run> --suffix epoch_10
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gsod.configs import DATASETS, config_for, run_config
from gsod.data_loader import make_dataset
from gsod.model import load_model
from gsod.model.losses import GSODLoss

PROGRESS = 0.1  # splatter and late losses still off, as when the NaNs started


def gaussian_stats(name: str, g, cam2world: torch.Tensor) -> str:
    """World Gaussians (B, ..., 3) -> their scale range, view-0 camera z range, opacity range."""
    mu = g.mu.flatten(1, -2)
    z = ((mu - cam2world[:, None, :3, 3]) * cam2world[:, None, :3, 2]).sum(-1)
    s, o = g.scale.flatten(), g.opacity.flatten()
    return (
        f"{name}: scale [{s.min():.3g}, {s.max():.3g}], view-0 z [{z.min():.3g}, {z.max():.3g}], "
        f"opacity [{o.min():.3g}, {o.max():.3g}], finite {bool(torch.isfinite(mu).all() and torch.isfinite(s).all())}"
    )


def main() -> None:
    """A few training-like steps with anomaly detection; the first non-finite backward's op and traceback."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--checkpoint", required=True, help="run directory")
    parser.add_argument("--suffix", default="epoch_10")
    parser.add_argument("--data", default=None, help="dataset root")
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = run_config(config_for(args.dataset), Path(args.checkpoint))
    model = load_model(cfg, args.checkpoint, args.suffix, device).train()
    model.anneal(PROGRESS)
    model.slot_attention.anneal(10**9)  # no slot noise
    criterion = GSODLoss(cfg.loss)
    dataset = make_dataset(cfg, args.data or cfg.data_root, "train")
    loader = DataLoader(dataset, batch_size=cfg.batch_scenes, shuffle=True)

    caught = {}
    render = model.render

    def catch(objects, background, cam2world, intrinsics, *rest):
        caught.update(objects=objects, cam2world=cam2world)
        return render(objects, background, cam2world, intrinsics, *rest)

    model.render = catch
    for i, item in enumerate(loader):
        if i == args.batches:
            print(f"no non-finite gradient in {args.batches} batches")
            break
        images, cams, ks = (item[k].to(device) for k in ("images", "cam2world", "intrinsics"))
        model.zero_grad(set_to_none=True)
        try:
            with torch.autograd.detect_anomaly(check_nan=True):
                loss = criterion(model(images, cams, ks), images, PROGRESS)[0]
                loss.backward()
        except RuntimeError:
            print(f"batch {i}: non-finite backward")
            print(gaussian_stats("refined", caught["objects"], caught["cam2world"][:, 0]))
            traceback.print_exc()  # the anomaly warning above it names the op's forward
            break
        stats = gaussian_stats("refined", caught["objects"], cams[:, 0])
        print(f"batch {i}: loss {float(loss):.4f}, grads finite; {stats}")


if __name__ == "__main__":
    main()
