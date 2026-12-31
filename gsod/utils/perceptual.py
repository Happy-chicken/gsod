"""LPIPS (needs `pip install lpips`): how different two images look, from a pretrained network's features."""

from __future__ import annotations

from functools import cache

import torch


@cache
def _network(net: str, device: torch.device) -> torch.nn.Module:
    """-> the LPIPS network on "alex" or "vgg", frozen, on device; loaded once."""
    import lpips

    return lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)


def lpips_distance(x: torch.Tensor, y: torch.Tensor, net: str) -> torch.Tensor:
    """Images x, y (N, 3, H, W) in [0, 1] -> their mean LPIPS on net."""
    return _network(net, x.device)(2 * x - 1, 2 * y - 1).mean()
