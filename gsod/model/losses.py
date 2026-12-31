"""Reconstruction loss (no masks), every view:

total = recon * MSE (images in [-1, 1]) + lpips * LPIPS (from late_start of training on)
        + (recon * MSE + lpips * LPIPS) of each earlier stage's render (aux_sketch,
          aux_refine), each with the same weight as the final one
        + box * mean object box half size + opacity * mean opacity of the refine and the grid
        + entropy * mean binary entropy of each pixel's object weight
        + adv * non-saturating GAN on every view's render (the discriminator trained apart, critic_loss),
          all four from late_start of training on
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.configs.base import LossConfig
from gsod.model.discriminator import Discriminator
from gsod.model.gsod import ModelOutput
from gsod.utils.perceptual import lpips_distance

LPIPS_NET = "vgg"  # not the evaluation's (AlexNet)


def opacity_l1(opacity: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    """Object opacities (B, K-1, G), the slots' presence (B, K-1) -> mean opacity before presence, slots
    weighted by presence: presses every Gaussian down, so only those the views need stay opaque."""
    o = opacity / presence[..., None].clamp_min(1e-6)
    return (presence * o.mean(-1)).sum() / presence.sum().clamp_min(1e-6)


def pixel_entropy(object_alpha: torch.Tensor) -> torch.Tensor:
    """Each pixel's object weight (B, V, H, W) -> its mean binary entropy: low when every pixel is all object or
    all background; only Gaussians that show are pushed (opaque where useful), hidden ones left to the L1."""
    o = object_alpha.clamp(1e-6, 1 - 1e-6)
    return -(o * o.log() + (1 - o) * (1 - o).log()).mean()


def photometric(rendered: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """Renders and images (..., 3, H, W) in [0, 1] -> MSE (images in [-1, 1]); every view at once."""
    return F.mse_loss(2.0 * rendered - 1.0, 2.0 * images - 1.0)


def perceptual(rendered: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """Renders and images (..., 3, H, W) in [0, 1] -> LPIPS; every view at once."""
    return lpips_distance(rendered.flatten(0, -4), images.flatten(0, -4), LPIPS_NET)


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
        late = progress >= cfg.late_start  # late terms, once objects exist
        with_lpips = late and cfg.lpips > 0
        terms = {"recon": photometric(outputs.rendered.rgb, images)}
        weights = {"recon": cfg.recon}
        if with_lpips:
            terms["lpips"] = perceptual(outputs.rendered.rgb, images)
            weights["lpips"] = cfg.lpips
        rgb_aux = outputs.rendered.rgb_aux
        covered = images[:, : rgb_aux.shape[2]]  # the views the earlier stages cover (first V')
        for name, render in zip(("aux_sketch", "aux_refine"), rgb_aux.unbind(1)):
            terms[name] = cfg.recon * photometric(render, covered)
            if with_lpips:
                terms[name] = terms[name] + cfg.lpips * perceptual(render, covered)
            weights[name] = 1.0
        if late:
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
