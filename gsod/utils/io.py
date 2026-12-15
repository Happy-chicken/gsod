"""Checkpoints (uORF layout: {suffix}_net_{name}.pth) and a PNG writer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


# -- checkpoints --------------------------------------------------------------
def save_networks(
    save_dir: str | Path,
    suffix: str,
    networks: Mapping[str, nn.Module],
    optimizers: Sequence[torch.optim.Optimizer] = (),
) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for name, net in networks.items():
        torch.save(net.state_dict(), save_dir / f"{suffix}_net_{name}.pth")
    for i, opt in enumerate(optimizers):
        torch.save(opt.state_dict(), save_dir / f"{suffix}_optimizer_{i}.pth")


def load_networks(
    save_dir: str | Path,
    suffix: str,
    networks: Mapping[str, nn.Module],
    optimizers: Sequence[torch.optim.Optimizer] = (),
    device: str | torch.device = "cuda",
) -> dict[str, object]:
    """Load weights (strict=False; missing / unexpected keys and tensors of another
    shape are reported and skipped); missing files are skipped. A network none of
    whose keys match raises."""
    save_dir = Path(save_dir)
    result: dict[str, object] = {}
    for name, net in networks.items():
        path = save_dir / f"{suffix}_net_{name}.pth"
        if not path.is_file():
            print(f"not found: {path}, skip {name}")
            continue
        state = torch.load(path, map_location=device)
        own = net.state_dict()
        reshaped = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
        if reshaped:
            print(f"{name}: {len(reshaped)} tensors of another shape, left as initialised: {reshaped[:4]}")
        state = {k: v for k, v in state.items() if k not in reshaped}
        result[name] = keys = net.load_state_dict(state, strict=False)
        if keys.missing_keys or keys.unexpected_keys:
            print(
                f"{name}: {len(keys.missing_keys)} missing, {len(keys.unexpected_keys)} unexpected keys: "
                f"{(keys.missing_keys + keys.unexpected_keys)[:4]}"
            )
        if len(keys.missing_keys) == len(own) > 0:
            raise RuntimeError(f"{path}: no key of {name} matches (a checkpoint of an older model?)")
    for i, opt in enumerate(optimizers):
        path = save_dir / f"{suffix}_optimizer_{i}.pth"
        if path.is_file():
            opt.load_state_dict(torch.load(path, map_location=device))
    return result


# -- PNG ----------------------------------------------------------------------
def save_png(path: str | Path, array: np.ndarray) -> Path:
    """Write an ``(H, W)`` grayscale or ``(H, W, 3)`` RGB ``uint8`` array (as RGB)."""
    array = np.asarray(array, dtype=np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) or (H, W), got {array.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)
    return path
