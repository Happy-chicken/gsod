"""Find where a checkpoint that NaNs first goes non-finite: the forward's first module with finite inputs and a
non-finite output, the raw head outputs and Gaussian ranges, then the backward (anomaly detection):
    python -m gsod.eval.nan_probe --dataset room_diverse --checkpoint checkpoints/<run> --suffix epoch_10
"""

from __future__ import annotations

import argparse
import dataclasses
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gsod.configs import DATASETS, config_for, run_config
from gsod.data_loader import make_dataset
from gsod.model import load_model
from gsod.model.losses import GSODLoss

PROGRESS = 0.1  # splatter and late losses still off, as when the NaNs started


def tensors(x) -> list[torch.Tensor]:
    """Every tensor in x (tensors, tuples, lists, dicts, dataclasses)."""
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for v in x for t in tensors(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in tensors(v)]
    if dataclasses.is_dataclass(x):
        return [t for f in dataclasses.fields(x) for t in tensors(getattr(x, f.name))]
    return []


def finite(x) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors(x) if t.is_floating_point())


def span(name: str, t: torch.Tensor) -> str:
    """name [min, max] over the finite values, and how many are not finite."""
    ok = t[torch.isfinite(t)]
    rng = f"[{ok.min():.3g}, {ok.max():.3g}]" if ok.numel() else "[-]"
    return f"{name} {rng} non-finite {int((~torch.isfinite(t)).sum())}/{t.numel()}"


def main() -> None:
    """One batch: forward with hooks (where non-finite values start), then backward with anomaly detection."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--checkpoint", required=True, help="run directory")
    parser.add_argument("--suffix", default="epoch_10")
    parser.add_argument("--data", default=None, help="dataset root")
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = run_config(config_for(args.dataset), Path(args.checkpoint))
    model = load_model(cfg, args.checkpoint, args.suffix, device).train()
    model.anneal(PROGRESS)
    model.slot_attention.anneal(10**9)  # no slot noise
    for name, net in model.networks().items():
        print(f"params {name}: finite {finite(list(net.parameters()))}")

    origins, raws, stages = [], {}, {}

    def hook(name):
        def check(module, inputs, output):
            if finite(inputs) and not finite(output):
                origins.append(f"{name} ({type(module).__name__})")

        return check

    for name, module in model.named_modules():
        if name:
            module.register_forward_hook(hook(name))
    dec = model.obj_decoder
    for name, mlp in (("sketch", dec.sketch_head.mlp), ("refine", dec.refine_head.mlp), ("region", dec.region.mlp)):
        mlp.register_forward_hook(lambda m, i, o, name=name: raws.__setitem__(name, o.detach()))
    dec.register_forward_hook(lambda m, i, o: stages.update(sketch=o[0][0], refined=o[0][1], box=o[1]))

    dataset = make_dataset(cfg, args.data or cfg.data_root, "train")
    item = next(iter(DataLoader(dataset, batch_size=cfg.batch_scenes, shuffle=True)))
    images, cams, ks = (item[k].to(device) for k in ("images", "cam2world", "intrinsics"))
    outputs = model(images, cams, ks)

    print("modules with finite inputs and a non-finite output, in call order (inner first):")
    for origin in origins[:10]:
        print("  ", origin)
    print(span("sketch head raw xyz", raws["sketch"][..., 0:3]), "|", span("log scale", raws["sketch"][..., 3:6]))
    print(span("refine head raw xyz", raws["refine"][..., 0:3]), "|", span("log scale", raws["refine"][..., 3:6]))
    print(span("region raw (shift 2, log extent 3)", raws["region"]))
    print(span("box extent", stages["box"].extent))
    for name in ("sketch", "refined"):
        g = stages[name]
        print(f"{name}: {span('scale', g.scale)} | {span('mu', g.mu)} | {span('opacity', g.opacity)}")

    loss = GSODLoss(cfg.loss)(outputs, images, PROGRESS)[0]
    print(f"loss {float(loss):.4f}")
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            loss.backward()
        print("backward finite")
    except RuntimeError:
        traceback.print_exc()


if __name__ == "__main__":
    main()
