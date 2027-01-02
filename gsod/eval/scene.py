"""One scene through the model, as a batch of one: what the metrics and the figures read, each part computed once
on first use. Slot roles: object, duplicate, haze (on background), empty, draws (no GT)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from gsod.eval.metrics import upsample_labels
from gsod.model.codebook import NUM_BLOCKS
from gsod.model.decoders import ObjectDecoder
from gsod.model.gsod import GSODModel, ModelOutput
from gsod.model.renderer import Decomposition, decompose, render
from gsod.structures import Cameras

# Share of a drawing slot's view-0 pixels that must be on GT objects for it to be an object (else haze).
ON_OBJECTS = 0.5
# An object slot owning fewer view-0 pixels than this draws nothing.
MIN_SLOT_PIXELS = 20
# A Gaussian more opaque than this is effective.
EFFECTIVE_OPACITY = 0.1
NAN = float("nan")
# Scene.slots' rows.
SLOT_COLUMNS = ("scene", "slot", "role", "gt_object", "iou", "gaussians", "effective", "opacity", "codes")


@dataclass
class Scene:
    """The dataset item (CPU), the model's output and cameras (batch of one), the attention's side, the model's
    object decoder."""

    item: dict
    output: ModelOutput
    cams: Cameras
    side: int
    decoder: ObjectDecoder

    @classmethod
    @torch.no_grad()
    def run(cls, model: GSODModel, item: dict, device: torch.device) -> Scene:
        """One dataset item through the model."""
        images, cam2world, ks = (item[key].to(device)[None] for key in ("images", "cam2world", "intrinsics"))
        output = model(images, cam2world, ks)
        return cls(item, output, model.cameras(cam2world, ks), model.input_size, model.obj_decoder)

    @property
    def id(self) -> int:
        return int(self.item["scene"])

    @property
    def n_views(self) -> int:
        return self.item["images"].shape[0]

    @cached_property
    def images(self) -> torch.Tensor:
        """The input views (V, 3, H, W) in [0, 1], on the model's device."""
        return self.item["images"].to(self.cams.cam2world.device)

    @cached_property
    def rgb(self) -> torch.Tensor:
        """The render (V, 3, H, W) in [0, 1]."""
        return self.output.rendered.rgb[0].clamp(0, 1)

    @cached_property
    def parts(self) -> Decomposition:
        """The render split per slot (batch of one)."""
        return decompose(self.output.objects, self.output.background, self.cams)

    @cached_property
    def mask(self) -> np.ndarray:
        """The rendered mask (V, H, W): each pixel's slot, 0 = background."""
        return self.parts.mask_idx[0].cpu().numpy()

    @cached_property
    def gt(self) -> np.ndarray | None:
        """The GT masks (V, H, W), 0 = background; None without."""
        gt = self.item.get("masks")
        return None if gt is None else gt.numpy().astype(np.int64)

    @cached_property
    def attn(self) -> np.ndarray:
        """Slot attention over view 0's tokens (K, s, s), row 0 = background."""
        return self.output.attn[0].float().cpu().numpy().reshape(-1, self.side, self.side)

    @cached_property
    def attn_mask(self) -> np.ndarray:
        """The attention's argmax at the images' size (H, W), background included."""
        return upsample_labels(self.attn.argmax(0), self.mask.shape[1:])

    @cached_property
    def box_uv(self) -> np.ndarray:
        """Each object slot's box corners and anchor (bottom centre) in every view's pixels (V, K-1, 9, 2);
        nan behind the camera."""
        corners = self.output.box.world_corners(self.output.frame)  # (1, K-1, 8, 3)
        points = torch.cat([corners, corners[..., :4, :].mean(-2, keepdim=True)], -2)
        flat = points.flatten(1, 2)[:, None]  # (1, 1, (K-1) * 9, 3), seen from every view
        uv = self.cams.pixels(flat).masked_fill(self.cams.to_camera(flat)[..., 2:] <= 0, NAN)
        return uv[0].unflatten(1, points.shape[1:3]).float().cpu().numpy()

    @cached_property
    def slots(self) -> list[dict]:
        """One row per object slot k = 1..K-1: scene, slot, role, gt_object (-1: none), iou (view 0),
        gaussians (how many it has), effective (those above EFFECTIVE_OPACITY), opacity (their mean, of all it has),
        codes (one per block, "17-5-..")."""
        gt, mask0 = self.gt, self.mask[0]
        opacity = self.output.objects.opacity[0]  # (K-1, G), 0: no Gaussian
        counts = (opacity > 0).sum(-1)
        effective = (opacity > EFFECTIVE_OPACITY).sum(-1).tolist()
        means = (opacity.sum(-1) / counts.clamp_min(1)).tolist()
        counts = counts.tolist()
        rows = []
        for k in range(1, self.attn.shape[0]):
            pixels = mask0 == k
            row = {"scene": self.id, "slot": k, "role": "empty", "gt_object": -1, "iou": NAN}
            row |= {"gaussians": counts[k - 1], "effective": effective[k - 1], "opacity": means[k - 1]}
            row["codes"] = "-".join(map(str, self.output.codes[0, k - 1].tolist()))
            if pixels.sum() >= MIN_SLOT_PIXELS:
                row["role"] = "draws"
                if gt is not None:
                    labels = gt[0][pixels]
                    if (labels > 0).mean() >= ON_OBJECTS:
                        obj = int(np.bincount(labels[labels > 0]).argmax())
                        target = gt[0] == obj
                        row["gt_object"] = obj
                        row["iou"] = float((pixels & target).sum() / (pixels | target).sum())
                        row["role"] = "object"
                    else:
                        row["role"] = "haze"
            rows.append(row)
        # Of several slots on the same GT object, all but the best (first on ties) are duplicates.
        claimed = set()
        for row in sorted((r for r in rows if r["role"] == "object"), key=lambda r: r["iou"], reverse=True):
            if row["gt_object"] in claimed:
                row["role"] = "duplicate"
            claimed.add(row["gt_object"])
        return rows

    @cached_property
    @torch.no_grad()
    def swaps(self) -> dict[str, torch.Tensor]:
        """The two object slots of best iou, codes exchanged between them, each staying at its place: "object" (every
        block) or "block m" -> the render (V, 3, H, W). Blocks of the same code in both left out; empty with fewer
        than two objects."""
        objects = sorted((r for r in self.slots if r["role"] == "object"), key=lambda r: r["iou"], reverse=True)
        if len(objects) < 2:
            return {}
        out = self.output
        pair = [row["slot"] - 1 for row in objects[:2]]
        codes = out.codes[0, pair]  # (2, NUM_BLOCKS)
        differ = (codes[0] != codes[1]).nonzero().flatten().tolist()
        edits = {"object": list(range(NUM_BLOCKS)), **{f"block {m}": [m] for m in differ}}
        renders = {}
        for name, swapped in edits.items():
            blocks = out.slots.unflatten(-1, (NUM_BLOCKS, -1)).clone()  # (1, K-1, NUM_BLOCKS, d)
            for m in swapped:
                blocks[0, pair, m] = blocks[0, pair[::-1], m]
            gaussians, _ = self.decoder(blocks.flatten(-2), out.presence, out.attn[:, 1:], out.frame)
            renders[name] = render(gaussians.to_world(out.frame), out.background, self.cams, False).rgb[0]
        return renders
