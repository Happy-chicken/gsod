"""Export a checkpoint's Gaussians as 3DGS .ply files (SuperSplat etc.):
    python -m gsod.eval.export --dataset room_diverse --checkpoint checkpoints/<run> --scenes 5
"""

from __future__ import annotations

import argparse
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gsod.configs import DATASETS, config_for, run_config, split_root
from gsod.data_loader import make_dataset
from gsod.eval.evaluate import forward_item
from gsod.model import load_model
from gsod.structures import Gaussians
from gsod.structures.gaussians import SH_C0

_REST = 15  # SH coefficients per channel beyond DC, degree 3


def _ply_fields(gaussians: Gaussians) -> dict[str, np.ndarray]:
    """Gaussians (N, ...) -> 3DGS .ply fields."""
    g = gaussians.map(lambda v: v.detach().float().cpu())
    n = g.mu.shape[0]
    rest = torch.zeros(n, 3, _REST)
    if g.sh1 is not None:
        rest[:, :, :3] = g.sh1.transpose(1, 2)  # (N, rgb, basis)
    return {
        "xyz": g.mu.numpy(),
        "normal": np.zeros((n, 3), np.float32),
        "f_dc": ((g.rgb - 0.5) / SH_C0).numpy(),
        "f_rest": rest.flatten(1).numpy(),
        "opacity": torch.logit(g.opacity.clamp(1e-6, 1 - 1e-6))[:, None].numpy(),
        "scale": g.scale.clamp_min(1e-8).log().numpy(),
        "rot": F.normalize(g.quat, dim=-1).numpy(),
    }


def _write_ply(path: str | Path, gaussians: Gaussians) -> Path:
    """Write Gaussians as a binary little-endian 3DGS .ply."""
    f = _ply_fields(gaussians)
    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(3 * _REST)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.concatenate(list(f.values()), 1).astype("<f4")  # _ply_fields' order is the header's
    header = (
        "\n".join(
            ["ply", "format binary_little_endian 1.0", f"element vertex {data.shape[0]}"]
            + [f"property float {name}" for name in names]
            + ["end_header"]
        )
        + "\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.encode("ascii") + data.tobytes())
    return path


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
    obj = objects.map(itemgetter(scene))  # (K-1, G, ...)
    bg = background.map(itemgetter(scene))  # (M, ...)

    def keep(g: Gaussians) -> Gaussians:
        mask = g.opacity > min_opacity
        return g.map(lambda v: v[mask])

    every = Gaussians.cat([obj.map(lambda v: v.flatten(0, 1)), bg], 0)
    parts = {"scene": every, "background": bg}
    parts |= {f"slot{k + 1}": obj.map(itemgetter(k)) for k in range(obj.mu.shape[0])}
    return [_write_ply(Path(out_dir) / f"{name}.ply", keep(g)) for name, g in parts.items()]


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
        scene_dir = out / f"sc{item['scene']:04d}"
        export_gaussians(scene_dir, result.objects, result.background, min_opacity=args.min_opacity)
    print(f"wrote {out}/sc####/{{scene,background,slot*}}.ply")


if __name__ == "__main__":
    main()
