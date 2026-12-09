"""Export a checkpoint's Gaussians as 3DGS .ply files (SuperSplat etc.):
    python -m gsod.eval.export --dataset room_diverse --checkpoint checkpoints/<run> --scenes 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gsod.configs import DATASETS
from gsod.eval.evaluate import forward_item, load_run
from gsod.structures import Gaussians
from gsod.utils.io import write_ply


def export_gaussians(
    out_dir: str | Path,
    objects: Gaussians,
    background: Gaussians,
    scene: int = 0,
    min_opacity: float = 0.0,
) -> list[Path]:
    """World object (B, K-1, G, ...) and background (B, M, ...) Gaussians of one scene of the batch ->
    3DGS .ply files (SuperSplat and other 3DGS viewers): scene.ply (all), background.ply,
    slot{k}.ply per object slot. Gaussians with opacity <= min_opacity are left out."""
    obj = objects.map(lambda v: v[scene])  # (K-1, G, ...)
    bg = background.map(lambda v: v[scene])  # (M, ...)

    def keep(g: Gaussians) -> Gaussians:
        mask = g.opacity > min_opacity
        return g.map(lambda v: v[mask])

    every = Gaussians.cat([obj.map(lambda v: v.flatten(0, 1)), bg], 0)
    out_dir = Path(out_dir)
    slots = [write_ply(out_dir / f"slot{k + 1}.ply", keep(obj.map(lambda v: v[k]))) for k in range(obj.mu.shape[0])]
    return [write_ply(out_dir / "scene.ply", keep(every)), write_ply(out_dir / "background.ply", keep(bg)), *slots]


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
    model, dataset = load_run(args.dataset, args.checkpoint, args.suffix, args.split, args.data, device)
    model.eval()

    out = Path(args.checkpoint) / "ply" / f"{args.split}_{args.suffix}"
    for i in range(min(args.scenes, len(dataset))):
        item = dataset[i]
        result = forward_item(model, item, device)
        scene = int(item.get("scene", i))
        export_gaussians(out / f"sc{scene:04d}", result.objects, result.floor, min_opacity=args.min_opacity)
    print(f"wrote {out}/sc####/{{scene,background,slot*}}.ply")


if __name__ == "__main__":
    main()
