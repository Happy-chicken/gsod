"""Export a checkpoint's Gaussians as 3DGS .ply files (SuperSplat etc.):
    python -m gsod.eval.export --dataset room_diverse --checkpoint checkpoints/<run> --scenes 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gsod.configs import DATASETS, config_for, run_config, split_root
from gsod.data_loader import make_dataset
from gsod.eval.evaluate import forward_item
from gsod.model import load_model
from gsod.utils.io import export_gaussians


def main() -> None:
    """Gaussians of the first scenes of a split -> <checkpoint>/ply/<split>_<suffix>/sc####/*.ply."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--checkpoint", required=True, help="run directory")
    parser.add_argument("--suffix", default="best")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", default=None, help="dataset root")
    parser.add_argument("--scenes", type=int, default=5)
    parser.add_argument("--min-opacity", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = run_config(config_for(args.dataset), Path(args.checkpoint))
    model = load_model(cfg, args.checkpoint, args.suffix, device).eval()
    dataset = make_dataset(cfg, split_root(cfg, args.split, args.data), args.split)

    out = Path(args.checkpoint) / "ply" / f"{args.split}_{args.suffix}"
    for i in range(min(args.scenes, len(dataset))):
        item = dataset[i]
        result = forward_item(model, item, device)
        scene = int(item.get("scene", i))
        export_gaussians(out / f"sc{scene:04d}", result.objects, result.floor, min_opacity=args.min_opacity)
    print(f"wrote {out}/sc####/{{scene,background,slot*}}.ply")


if __name__ == "__main__":
    main()
