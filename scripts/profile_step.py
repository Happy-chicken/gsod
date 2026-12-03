"""Time one training step by stage on the GPU (eager, no torch.compile), e.g.

    python scripts/profile_step.py --dataset room_chair --data data/room_chair/room_chair_train

Times each top-level network's forward (and, inside the object decoder, its parts), every splat
call, the loss and the backward, averaged over --steps steps after --warmup. Works on older
commits of the model too (it times whichever of the parts exist), so two commits can be compared.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gsod.model.gsod as gsod_module  # noqa: E402
from gsod.configs import config_for  # noqa: E402
from gsod.data_loader import make_dataset  # noqa: E402
from gsod.model import build_model  # noqa: E402
from gsod.model.losses import GSODLoss  # noqa: E402

PARTS = [  # (label, attribute path); missing ones are skipped
    ("dino encoder", "encoder"),
    ("slot attention", "slot_attention"),
    ("depth net", "depth"),
    ("background decoder", "bg_decoder"),
    ("object decoder (all)", "obj_decoder"),
    ("  sketch layers", "obj_decoder.sketch_layers"),
    ("  refine layers", "obj_decoder.refine_layers"),
    ("  pixel U-Net", "obj_decoder.pixel_encoder"),
    ("  decoder layers", "obj_decoder.layers"),
    ("  lifter", "obj_decoder.lifter"),
    ("  lifter", "lifter"),
]


def _get(model, path: str):
    for name in path.split("."):
        model = getattr(model, name, None)
        if model is None:
            return None
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    cfg = config_for(args.dataset)
    if args.data:
        cfg.data_root = args.data
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    model = build_model(cfg).to(device).train()
    criterion = GSODLoss(cfg.loss)
    dataset = make_dataset(cfg, cfg.data_root, "train")
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_scenes, shuffle=True, drop_last=True)

    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    recording = [False]

    def timed(label: str, fn):
        def wrapper(*a, **kw):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            if recording[0]:
                totals[label] += time.perf_counter() - start
                counts[label] += 1
            return out

        return wrapper

    seen = set()
    for label, path in PARTS:
        module = _get(model, path)
        if module is None or id(module) in seen:
            continue
        seen.add(id(module))
        if isinstance(module, torch.nn.ModuleList):
            for layer in module:
                layer.forward = timed(label, layer.forward)
        else:
            module.forward = timed(label, module.forward)
    gsod_module.splat = timed("splat (all calls)", gsod_module.splat)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    step, it = 0, iter(loader)
    while step < args.warmup + args.steps:
        try:
            item = next(it)
        except StopIteration:
            it = iter(loader)
            item = next(it)
        recording[0] = step >= args.warmup
        images, cams, ks = (item[k].to(device) for k in ("images", "cam2world", "intrinsics"))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(images, cams, ks)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss, _ = criterion(outputs, images, 0.5)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if recording[0]:
            for label, dt in (("forward (whole model)", t1 - t0), ("loss", t2 - t1), ("backward + step", t3 - t2)):
                totals[label] += dt
                counts[label] += 1
        step += 1

    n = args.steps
    print(f"{args.dataset}: batch {cfg.batch_scenes} scenes x {images.shape[1]} views, {len(loader)} steps per epoch")
    for label in ["forward (whole model)"] + [lbl for lbl, _ in PARTS] + ["splat (all calls)", "loss", "backward + step"]:
        if label in totals:
            print(f"  {label:<24} {1000 * totals[label] / n:8.1f} ms/step  ({counts[label] // n} calls)")
    step_ms = 1000 * sum(totals[k] for k in ("forward (whole model)", "loss", "backward + step")) / n
    print(f"  {'step':<24} {step_ms:8.1f} ms  -> {step_ms * len(loader) / 1000:.0f} s/epoch (eager, no data loading)")


if __name__ == "__main__":
    main()
