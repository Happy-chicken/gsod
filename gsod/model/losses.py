"""Reconstruction loss (no masks), every view:

total = recon * MSE (images in [-1, 1]) + ssim * (1 - SSIM)
        + (recon * MSE + ssim * (1 - SSIM)) of each earlier stage's render (aux_sketch,
          aux_refine), each with the same weight as the final one
        + score * error of the refine's scores, against aux_refine's gradient at its Gaussians
        + box * mean object box half size + opacity * mean opacity of the refine and the grid
        + entropy * mean binary entropy of each pixel's object weight
        + adv * non-saturating GAN on every view's render (the discriminator trained apart, critic_loss),
          the last four from late_start of training on
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.configs.base import LossConfig
from gsod.model.discriminator import Discriminator
from gsod.model.gsod import ModelOutput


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


def opacity_l1(opacity: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    """Object opacities (B, K-1, G), 0: no Gaussian there, the slots' presence (B, K-1) -> mean opacity before
    presence, slots weighted by presence: presses every Gaussian down, so only those the views need stay opaque."""
    o = opacity / presence[..., None].clamp_min(1e-6)
    mean = o.sum(-1) / (opacity > 0).sum(-1).clamp_min(1)
    return (presence * mean).sum() / presence.sum().clamp_min(1e-6)


def pixel_entropy(object_alpha: torch.Tensor) -> torch.Tensor:
    """Each pixel's object weight (B, V, H, W) -> its mean binary entropy: low when every pixel is all object or
    all background; only Gaussians that show are pushed (opaque where useful), hidden ones left to the L1."""
    o = object_alpha.clamp(1e-6, 1 - 1e-6)
    return -(o * o.log() + (1 - o) * (1 - o).log()).mean()


def score_loss(score: torch.Tensor, mu: torch.Tensor, loss: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    """Gaussians' scores (B, K-1, G), their centres, a loss of their render, the slots' presence (B, K-1) -> mean
    |score - target|, slots weighted by presence; target: how much the loss would change by moving the Gaussian, g,
    as g / (g + the slot's mean g): 0.5 for an average one."""
    (grad,) = torch.autograd.grad(loss, mu, retain_graph=True)  # through the render only, not the networks
    g = grad.norm(dim=-1)
    target = g / (g + g.mean(-1, keepdim=True)).clamp_min(1e-12)
    error = (score - target).abs().mean(-1)
    return (presence * error).sum() / presence.sum().clamp_min(1e-6)


def photometric(rendered: torch.Tensor, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Renders and images (..., 3, H, W) in [0, 1] -> MSE (images in [-1, 1]), 1 - SSIM; every view at once."""
    rendered, images = rendered.flatten(0, -4), images.flatten(0, -4)
    return F.mse_loss(2.0 * rendered - 1.0, 2.0 * images - 1.0), 1.0 - ssim(rendered, images)


def critic_loss(critic: Discriminator, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Images and renders (N, 3, H, W) -> the discriminator's logistic loss; no gradient to the renders."""
    return F.softplus(critic(fake.detach())).mean() + F.softplus(-critic(real)).mean()


def r1_penalty(critic: Discriminator, real: torch.Tensor) -> torch.Tensor:
    """Images (N, 3, H, W) -> the squared gradient norm of the discriminator at them (R1)."""
    real = real.detach().requires_grad_(True)
    # forward, not the compiled call: compiled graphs have no double backward.
    (grad,) = torch.autograd.grad(critic.forward(real).sum(), real, create_graph=True)
    return grad.square().flatten(1).sum(1).mean()


def fool(critic: Discriminator, fake: torch.Tensor) -> torch.Tensor:
    """Renders (N, 3, H, W) -> the generator's non-saturating loss; the discriminator's weights frozen."""
    critic.requires_grad_(False)
    loss = F.softplus(-critic(fake)).mean()
    critic.requires_grad_(True)
    return loss


class GSODLoss(nn.Module):
    """The model's loss; critic: the discriminator the adv term fools (None when adv = 0)."""

    def __init__(self, cfg: LossConfig, critic: Discriminator | None = None):
        super().__init__()
        self.cfg = cfg
        self.critic = critic

    def forward(
        self, outputs: ModelOutput, images: torch.Tensor, progress: float = 1.0
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """images (B, V, 3, H, W), progress: fraction of training done -> (total, per-term values for
        logging; tensors, so no GPU sync)."""
        cfg = self.cfg
        mse, dssim = photometric(outputs.rendered.rgb, images)
        terms = {"recon": mse, "ssim": dssim}
        weights = {"recon": cfg.recon, "ssim": cfg.ssim}
        rgb_aux = outputs.rendered.rgb_aux
        covered = images[:, : rgb_aux.shape[2]]  # the views the earlier stages cover (first V')
        for name, render in zip(("aux_sketch", "aux_refine"), rgb_aux.unbind(1)):
            mse, dssim = photometric(render, covered)
            terms[name] = cfg.recon * mse + cfg.ssim * dssim
            weights[name] = 1.0
        if cfg.score > 0:  # where the refine draws the images worst: where the grid splits its cells
            terms["score"] = score_loss(outputs.score, outputs.stages[1].mu, terms["aux_refine"], outputs.presence)
            weights["score"] = cfg.score
        if progress >= cfg.late_start:  # late terms, once objects exist
            if cfg.box > 0:  # object box half sizes, scene units
                terms["box"] = outputs.box.extent.mean()
                weights["box"] = cfg.box
            if cfg.opacity > 0:  # useful Gaussians opaque, useless ones (hidden, unseen) transparent
                opacity = torch.cat([g.opacity for g in outputs.stages[1:]], -1)  # all but the sketch's
                terms["opacity"] = opacity_l1(opacity, outputs.presence)
                weights["opacity"] = cfg.opacity
            if cfg.entropy > 0:  # each pixel all object or all background: thin parts solid for the masks
                terms["entropy"] = pixel_entropy(outputs.rendered.object_alpha)
                weights["entropy"] = cfg.entropy
            if self.critic is not None:  # renders as real as the images
                terms["adv"] = fool(self.critic, outputs.rendered.rgb.flatten(0, 1))
                weights["adv"] = cfg.adv
        total = sum(weights[name] * value for name, value in terms.items())
        logged = {name: value.detach() for name, value in terms.items()}
        logged["total"] = total.detach()
        return total, logged
