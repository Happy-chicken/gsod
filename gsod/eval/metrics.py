"""ARI, FG-ARI and PSNR (numpy), SSIM (torch)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["ari", "fg_ari", "psnr", "ssim", "upsample_labels"]


def _comb2(x: np.ndarray) -> np.ndarray:
    return x * (x - 1.0) / 2.0


def ari(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Adjusted Rand index (as sklearn) over mask pixels; nan if < 2."""
    gt = np.asarray(gt).ravel()
    pred = np.asarray(pred).ravel()
    if mask is not None:
        keep = np.asarray(mask, dtype=bool).ravel()
        gt, pred = gt[keep], pred[keep]
    n = gt.size
    if n < 2:
        return float("nan")
    _, gt = np.unique(gt, return_inverse=True)
    _, pred = np.unique(pred, return_inverse=True)
    n_pred = int(pred.max()) + 1
    cont = np.bincount(gt * n_pred + pred, minlength=(int(gt.max()) + 1) * n_pred)
    cont = cont.reshape(-1, n_pred).astype(np.float64)

    sum_ij = _comb2(cont).sum()
    sum_a = _comb2(cont.sum(axis=1)).sum()
    sum_b = _comb2(cont.sum(axis=0)).sum()
    expected = sum_a * sum_b / _comb2(float(n))
    maximum = 0.5 * (sum_a + sum_b)
    if maximum == expected:
        return 1.0
    return float((sum_ij - expected) / (maximum - expected))


def fg_ari(gt: np.ndarray, pred: np.ndarray) -> float:
    """ARI over ground-truth foreground pixels (gt > 0); nan if none."""
    return ari(gt, pred, mask=np.asarray(gt) > 0)


def upsample_labels(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of an (h, w) label map to size = (H, W)."""
    h, w = labels.shape
    rows = (np.arange(size[0]) * h) // size[0]
    cols = (np.arange(size[1]) * w) // size[1]
    return labels[rows[:, None], cols[None, :]]


def psnr(mse: float) -> float:
    """PSNR (dB) of a mean squared error, images in [0, 1]; nan stays nan."""
    if math.isnan(mse):
        return mse
    return -10.0 * math.log10(max(mse, 1e-12))


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    """-> a normalised size x size Gaussian kernel per channel (channels, 1, size, size)."""
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window = g[:, None] @ g[None, :]
    return window.expand(channels, 1, size, size)


def ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM over channels and batches; x, y in [0, 1], shape (B, C, H, W)."""
    window = _gaussian_window(size, sigma, x.shape[1], x.device, x.dtype)

    def blur(z: torch.Tensor) -> torch.Tensor:
        return F.conv2d(z, window, padding=size // 2, groups=x.shape[1])

    mu_x, mu_y = blur(x), blur(y)
    mu_xx, mu_yy, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    sig_xx = blur(x * x) - mu_xx
    sig_yy = blur(y * y) - mu_yy
    sig_xy = blur(x * y) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
    den = (mu_xx + mu_yy + c1) * (sig_xx + sig_yy + c2)
    return (num / den).mean()
