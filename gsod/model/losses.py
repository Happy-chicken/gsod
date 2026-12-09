"""Reconstruction loss (no masks), every view:

total = recon * MSE (images in [-1, 1]) + ssim * (1 - SSIM)
        + (recon * MSE + ssim * (1 - SSIM)) of each earlier stage's render (aux_sketch,
          aux_refine), each with the same weight as the final one (DETR's aux losses)
        + box * mean object box half size + opacity * mean opacity of the refine and the grid
        + entropy * mean binary entropy of each pixel's object weight, all three from late_start of training on
"""

from __future__ import annotations

from typing import Annotated as Shaped

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from gsod.configs.base import LossConfig
from gsod.structures import ModelOutput


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> Shaped[Tensor, "C 1 size size"]:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window = g[:, None] @ g[None, :]
    return window.expand(channels, 1, size, size)


def ssim(
    x: Shaped[Tensor, "B C H W"], y: Shaped[Tensor, "B C H W"], size: int = 11, sigma: float = 1.5
) -> Shaped[Tensor, ""]:
    """Mean SSIM over channels and batches; x, y in [0, 1]."""
    window = _gaussian_window(size, sigma, x.shape[1], x.device, x.dtype)
    pad = size // 2
    groups = x.shape[1]
    mu_x = F.conv2d(x, window, padding=pad, groups=groups)
    mu_y = F.conv2d(y, window, padding=pad, groups=groups)
    mu_xx, mu_yy, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    sig_xx = F.conv2d(x * x, window, padding=pad, groups=groups) - mu_xx
    sig_yy = F.conv2d(y * y, window, padding=pad, groups=groups) - mu_yy
    sig_xy = F.conv2d(x * y, window, padding=pad, groups=groups) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
    den = (mu_xx + mu_yy + c1) * (sig_xx + sig_yy + c2)
    return (num / den).mean()


def opacity_l1(opacity: Shaped[Tensor, "B K-1 G"], presence: Shaped[Tensor, "B K-1"]) -> Shaped[Tensor, ""]:
    """Object opacities, the slots' presence -> mean opacity before presence, slots
    weighted by presence: presses every Gaussian down, so only those the views need stay opaque (3DGS-MCMC)."""
    o = opacity / presence[..., None].clamp_min(1e-6)
    return (presence * o.mean(-1)).sum() / presence.sum().clamp_min(1e-6)


def pixel_entropy(object_alpha: Shaped[Tensor, "B V H W"]) -> Shaped[Tensor, ""]:
    """Each pixel's object weight -> its mean binary entropy: low when every pixel is all object or
    all background; only Gaussians that show are pushed (opaque where useful), hidden ones left to the L1."""
    o = object_alpha.clamp(1e-6, 1 - 1e-6)
    return -(o * o.log() + (1 - o) * (1 - o).log()).mean()


class GSODLoss(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    def forward(
        self, outputs: ModelOutput, images: Shaped[Tensor, "B V 3 H W"], progress: float = 1.0
    ) -> tuple[Shaped[Tensor, ""], dict[str, Shaped[Tensor, ""]]]:
        """progress: fraction of training done -> (total, per-term values for
        logging; tensors, so no GPU sync)."""
        cfg = self.cfg
        views = images  # (B, V, 3, H, W)
        rendered, images = outputs.render.rgb.flatten(0, -4), images.flatten(0, -4)  # every view of every scene
        terms = {
            "recon": F.mse_loss(2.0 * rendered - 1.0, 2.0 * images - 1.0),
            "ssim": 1.0 - ssim(rendered, images),
        }
        weights = {"recon": cfg.recon, "ssim": cfg.ssim}
        target = views[:, : outputs.rgb_aux.shape[2]].flatten(0, -4)  # the views they cover (first V')
        for name, render in zip(("aux_sketch", "aux_refine"), outputs.rgb_aux.unbind(1)):
            pre = render.flatten(0, -4)
            terms[name] = cfg.recon * F.mse_loss(2.0 * pre - 1.0, 2.0 * target - 1.0) + cfg.ssim * (
                1.0 - ssim(pre, target)
            )
            weights[name] = 1.0
        if progress >= cfg.late_start:  # late terms, once objects exist
            if cfg.box > 0:  # object box half sizes, scene units
                terms["box"] = outputs.boxes.extent.mean()
                weights["box"] = cfg.box
            if cfg.opacity > 0:  # useful Gaussians opaque, useless ones (hidden, unseen) transparent
                terms["opacity"] = opacity_l1(outputs.opacity, outputs.boxes.presence)
                weights["opacity"] = cfg.opacity
            if cfg.entropy > 0:  # each pixel all object or all background: thin parts solid for the masks
                terms["entropy"] = pixel_entropy(outputs.render.object_alpha)
                weights["entropy"] = cfg.entropy
        total = sum(weights[name] * value for name, value in terms.items())
        logged = {name: value.detach() for name, value in terms.items()}
        logged["total"] = total.detach()
        return total, logged
