"""Edit a checkpoint's objects through their slots: whole objects (remove, move, swap), single blocks (swap, other
codes), and how much each block changes each attribute:
    python -m gsod.eval.edit --dataset clevr567 --scenes 20
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from gsod.configs import DATASETS, config_for, latest_run_dir, run_config, split_root
from gsod.data_loader import first_scenes, make_dataset
from gsod.eval.figures import PANEL_VIEWS, Tiles, _rgb
from gsod.eval.scene import EFFECTIVE_OPACITY, Scene
from gsod.model import GSODModel, load_model
from gsod.model.codebook import NUM_BLOCKS
from gsod.model.renderer import render
from gsod.structures import Gaussians
from gsod.utils.io import save_png

MOVE = 0.4  # how far the moved object goes, across view 0 towards its middle (units of R)
CODES_TRIED = 8  # a block's most used codes, its own left out
ATTRIBUTES = ("colour", "size", "shape", "position")


# Edits: slots (1, K, C) -> slots (1, K, C), or scene-frame Gaussians (1, K, G, ...).
def swap(slots: torch.Tensor, pair: list[int], blocks: int | slice) -> torch.Tensor:
    """The given blocks exchanged between two slots."""
    edited = slots.clone()
    x = edited[0].unflatten(-1, (NUM_BLOCKS, -1))  # a view of edited
    x[pair, blocks] = x[pair[::-1], blocks]
    return edited


def set_code(slots: torch.Tensor, k: int, m: int, code: torch.Tensor) -> torch.Tensor:
    """Slot k's block m replaced by a code (d,)."""
    edited = slots.clone()
    edited[0].unflatten(-1, (NUM_BLOCKS, -1))[k, m] = code
    return edited


def other_codes(model: GSODModel, slots: torch.Tensor, k: int, m: int) -> list[int]:
    """-> block m's CODES_TRIED most used codes, slot k's own left out."""
    codebook = model.codebook
    block = slots[0, k].unflatten(-1, (NUM_BLOCKS, -1))[m]
    own = (codebook.codes[m] - block).square().sum(-1).argmin()
    ranked = codebook.counts[m].argsort(descending=True)
    return ranked[ranked != own][:CODES_TRIED].tolist()


def decode(model: GSODModel, scene: Scene, slots: torch.Tensor, presence: torch.Tensor | None = None) -> Gaussians:
    """Slots (1, K, C), their presence (the scene's if None) -> Gaussians (1, K, G, ...), scene frame."""
    out = scene.output
    presence = out.presence if presence is None else presence
    return model.obj_decoder(slots, presence, out.attn[:, 1:], out.frame)[0]


def draw(scene: Scene, objects: Gaussians) -> torch.Tensor:
    """Scene-frame object Gaussians, with the scene's background -> every view (V, 3, H, W)."""
    out = scene.output
    return render(objects.to_world(out.frame), out.background, scene.cams, False).rgb[0]


def object_edits(model: GSODModel, scene: Scene, targets: list[int]) -> dict[str, torch.Tensor]:
    """The first target removed, moved, swapped with the second (if any) -> name: every view (V, 3, H, W)."""
    out, k = scene.output, targets[0]
    presence = out.presence.clone()
    presence[0, k] = 0.0
    moved = decode(model, scene, out.slots)
    mu = moved.mu.clone()
    mu[0, k, :, 1] += -MOVE if out.box.anchor[0, k, 1] > 0 else MOVE
    edits = {"remove": decode(model, scene, out.slots, presence), "move": replace(moved, mu=mu)}
    if len(targets) > 1:
        edits["swap object"] = decode(model, scene, swap(out.slots, targets[:2], slice(None)))
    return {name: draw(scene, objects) for name, objects in edits.items()}


# What a block changes.
def describe(objects: Gaussians, k: int) -> dict[str, torch.Tensor]:
    """Object k's effective Gaussians, opacity-weighted -> mean colour (3,), rms radius, centre on the floor (2,);
    their centres about the object's, in units of its radius (N, 3), and weights (N,)."""
    g = objects.map(lambda v: v[0, k])
    keep = g.opacity >= g.opacity.max().clamp(max=EFFECTIVE_OPACITY)  # the most opaque at least
    g = g.map(lambda v: v[keep])
    w = g.opacity.clamp_min(1e-6)
    w = w / w.sum()
    centre = w @ g.mu
    offsets = g.mu - centre
    radius = (w @ (offsets.square().sum(-1) + g.scale.square().sum(-1))).sqrt()
    return {"colour": w @ g.rgb, "radius": radius, "centre": centre[:2], "points": offsets / radius, "weights": w}


def change(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[float]:
    """Two describe()s of an object -> how far apart, per ATTRIBUTES: RGB distance; log ratio of radii; Chamfer
    distance of the points; distance on the floor (units of R)."""
    gaps = torch.cdist(a["points"], b["points"])
    shape = 0.5 * (a["weights"] @ gaps.amin(1) + b["weights"] @ gaps.amin(0))
    size = (a["radius"] / b["radius"]).log().abs()
    return [float(x) for x in ((a["colour"] - b["colour"]).norm(), size, shape, (a["centre"] - b["centre"]).norm())]


# Output.
def sheet(rows: list[Tiles]) -> np.ndarray:
    """Rows of captioned tiles of one size -> one image, captions in the tiles' corners; short rows end black."""
    h, w = rows[0][0][0].shape[:2]
    canvas = Image.new("RGB", (w * max(map(len, rows)), h * len(rows)))
    pen = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        for j, (image, caption) in enumerate(row):
            canvas.paste(Image.fromarray(image), (j * w, i * h))
            pen.text((j * w + 2, i * h + 2), caption, fill="white", stroke_width=1, stroke_fill="black")
    return np.asarray(canvas)


def edit_scene(model: GSODModel, scene: Scene, out_dir: Path) -> np.ndarray | None:
    """Writes the scene's sheets; -> each block's mean change of its best object (NUM_BLOCKS, ATTRIBUTES); None
    without an object."""
    found = [row for row in scene.slots if row["role"] in ("object", "draws")]
    targets = [r["slot"] - 1 for r in sorted(found, key=lambda r: np.nan_to_num(r["iou"]), reverse=True)]
    if not targets:
        return None
    slots, k = scene.output.slots, targets[0]
    views = [v for v in PANEL_VIEWS if v < scene.n_views]

    def by_view(edits: dict[str, torch.Tensor]) -> np.ndarray:  # a row per view, a column per edit
        return sheet([[(_rgb(rgb[v]), name) for name, rgb in edits.items()] for v in views])

    original = {"input": scene.images, "render": scene.rgb}
    save_png(out_dir / "objects.png", by_view(original | object_edits(model, scene, targets)))
    if len(targets) > 1:
        swapped = [decode(model, scene, swap(slots, targets[:2], m)) for m in range(NUM_BLOCKS)]
        swaps = {f"swap b{m}": draw(scene, objects) for m, objects in enumerate(swapped)}
        save_png(out_dir / "blocks.png", by_view(original | swaps))

    before = describe(decode(model, scene, slots), k)
    changes, renders = [], []  # per block: per code
    for m in range(NUM_BLOCKS):
        codes = other_codes(model, slots, k, m)
        edited = [decode(model, scene, set_code(slots, k, m, model.codebook.codes[m, c])) for c in codes]
        changes.append([change(before, describe(objects, k)) for objects in edited])
        drawn = {f"b{m} c{c}": draw(scene, objects) for c, objects in zip(codes, edited)}
        renders.append({"render": scene.rgb} | drawn)
    for v in views:
        rows = [[(_rgb(rgb[v]), name) for name, rgb in row.items()] for row in renders]
        save_png(out_dir / f"codes_view{v}.png", sheet(rows))
    return np.array(changes).mean(1)


def write_table(path: Path, table: np.ndarray) -> None:
    """Mean changes (NUM_BLOCKS, ATTRIBUTES) -> a CSV, with each block's share of an attribute's change; printed."""
    share = table / np.maximum(table.sum(0), 1e-12)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block", *ATTRIBUTES, *(f"{name}_share" for name in ATTRIBUTES)])
        writer.writerows([m, *table[m], *share[m]] for m in range(NUM_BLOCKS))
    print("each block's share of an attribute's change (columns sum to 1)")
    print("block " + "".join(f"{name:>10}" for name in ATTRIBUTES))
    for m in range(NUM_BLOCKS):
        print(f"{m:>5} " + "".join(f"{x:>10.2f}" for x in share[m]))


@torch.no_grad()
def main() -> None:
    """Edits of the first scenes of a split -> <checkpoint>/edits/<split>/: sc####/*.png, attributes.csv."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--checkpoint", default=None, help="run directory (default: the latest)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", default=None, help="dataset root")
    parser.add_argument("--scenes", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = config_for(args.dataset)
    checkpoint = args.checkpoint or latest_run_dir(cfg.dataset_mode)
    if checkpoint is None:
        raise FileNotFoundError("no timestamped checkpoint found; pass --checkpoint explicitly")
    cfg = run_config(cfg, checkpoint)
    model = load_model(cfg, checkpoint, "latest", device).eval()
    dataset = make_dataset(cfg, split_root(cfg, args.split, args.data), args.split, load_masks=True)
    dataset = first_scenes(dataset, args.scenes)

    out = Path(checkpoint) / "edits" / args.split
    tables = []
    for i in range(len(dataset)):
        scene = Scene.run(model, dataset[i], device)
        tables.append(edit_scene(model, scene, out / f"sc{scene.id:04d}"))
    tables = [table for table in tables if table is not None]
    if not tables:
        raise RuntimeError("no slot draws an object in these scenes: nothing to edit")
    write_table(out / "attributes.csv", np.mean(tables, 0))
    print(f"wrote {out}: {len(tables)} of {len(dataset)} scenes")


if __name__ == "__main__":
    main()
