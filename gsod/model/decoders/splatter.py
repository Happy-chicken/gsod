"""Splatter: one Gaussian per view-0 pixel (background ones too), owned by a slot.

Ownership: one cross attention from each pixel (its U-Net feature + PE) to the slots and a learned empty
slot, biased by the log of the refine prior (each slot's share of the pixel in the refined objects + floor
rendered into view 0, at least PRIOR_MIN; the empty slot: a learned bias). The query starts at zero, so the
ownership starts as the prior. Its output (the ownership-weighted slots) and the pixel go into the Gaussian's
MLP. Depth along the pixel's ray: the prior depth x exp(bounded residual); colour: the pixel's + a residual
(zero at first); opacity x (1 - empty share). Scene frame.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import FLOOR_HALF
from gsod.model.layers import positional_encoding, shift_colour
from gsod.structures import Gaussians, SceneFrame

PE_BANDS = 6
PRIOR_MIN = 1e-3  # least prior share: the attention corrects edges, cannot flip a region
EMPTY_INIT = 1e-2  # the empty slot's prior share at first
DEPTH_RANGE = 0.5  # bound of the log-depth residual
# Per pixel: depth residual (1), log scale (3), quat (4), opacity (1), rgb (3), sh1 (9).
_N_OUT = 21


def ground_depth(frame: SceneFrame, image_size: tuple[int, int]) -> torch.Tensor:
    """-> camera z (B, H*W), scene units, where each view-0 pixel's ray first meets the floor z = 0 or
    the wall of the floor disc (radius FLOOR_HALF): the prior where no refined object covers."""
    rays = frame.pixel_rays(image_size) @ frame.rot.mT  # scene frame, per unit of camera z
    o = frame.origin[:, None]
    down = rays[..., 2] < -1e-6
    t_floor = torch.where(down, -o[..., 2] / rays[..., 2].clamp(max=-1e-6), torch.full_like(rays[..., 2], math.inf))
    a = rays[..., :2].square().sum(-1).clamp_min(1e-8)
    b = (o[..., :2] * rays[..., :2]).sum(-1)
    c = o[..., :2].square().sum(-1) - FLOOR_HALF**2
    t_wall = (-b + (b.square() - a * c).clamp_min(0.0).sqrt()) / a
    return torch.minimum(t_floor, t_wall)


class SplatterDecoder(nn.Module):
    """View-0 pixel features and the slots -> a Gaussian per pixel and its ownership."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.scale = d**-0.5
        pe_dim = 3 + 6 * PE_BANDS
        self.empty = nn.Parameter(torch.randn(z_dim) * 0.1)
        self.empty_bias = nn.Parameter(torch.tensor(math.log(EMPTY_INIT)))
        self.to_q = nn.Linear(z_dim + pe_dim, d)
        self.to_k = nn.Linear(z_dim, d)
        self.to_v = nn.Linear(z_dim, d)
        self.mlp = nn.Sequential(
            nn.Linear(z_dim + pe_dim + d, d), nn.ReLU(True), nn.Linear(d, d), nn.ReLU(True), nn.Linear(d, _N_OUT)
        )
        with torch.no_grad():
            self.to_q.weight.zero_()  # ownership = the prior at first
            self.to_q.bias.zero_()
            out = self.mlp[-1]
            out.weight.mul_(0.1)
            out.weight[0].zero_()  # at the prior depth at first
            out.weight[9:12].zero_()  # the pixel's colour at first
            out.weight[12:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[4] = 1.0  # identity quaternion (wxyz)

    def forward(
        self,
        features: torch.Tensor,
        slots: torch.Tensor,
        prior: torch.Tensor,
        depth: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
    ) -> tuple[Gaussians, torch.Tensor]:
        """Pixel features (B, C, H, W), every slot (B, K, C), the refine prior: shares (B, K, H, W) and depth
        (B, H*W), camera z, scene units; view 0 (B, 3, H, W) -> Gaussians (B, H*W, ...), ownership
        (B, H*W, K + 1; last: empty)."""
        b, _, h, w = features.shape
        n = h * w
        vv, uu = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=features.device, dtype=features.dtype),
            torch.linspace(-1.0, 1.0, w, device=features.device, dtype=features.dtype),
            indexing="ij",
        )
        uv = torch.stack([uu, vv, torch.zeros_like(uu)], -1).reshape(n, 3)
        x = torch.cat([features.flatten(2).transpose(1, 2), positional_encoding(uv, PE_BANDS).expand(b, -1, -1)], -1)

        keys = torch.cat([slots, self.empty.expand(b, 1, -1)], 1)  # (B, K + 1, C)
        logits = torch.einsum("bnd,bkd->bnk", self.to_q(x), self.to_k(keys)) * self.scale
        bias = torch.cat(
            [prior.flatten(2).transpose(1, 2).clamp_min(PRIOR_MIN).log(), self.empty_bias.expand(b, n, 1)], -1
        )
        owner = (logits + bias).softmax(-1)  # (B, N, K + 1)
        raw = self.mlp(torch.cat([x, owner @ self.to_v(keys)], -1))

        z = depth * torch.exp(DEPTH_RANGE * torch.tanh(raw[..., 0]))  # (B, N)
        rays = frame.pixel_rays((h, w))  # (B, N, 3), camera frame, z = 1
        k = frame.intrinsics
        pixel = z.detach() / (k[:, 0, 0] * k[:, 1, 1]).sqrt()[:, None]  # one view-0 pixel at that depth
        gaussians = Gaussians(
            mu=(rays * z[..., None]) @ frame.rot.mT + frame.origin[:, None],
            scale=pixel[..., None] * torch.exp(raw[..., 1:4]),
            quat=F.normalize(raw[..., 4:8], dim=-1),
            opacity=torch.sigmoid(raw[..., 8]) * (1.0 - owner[..., -1]),  # the empty slot hands the pixel over
            rgb=shift_colour(image.flatten(2).transpose(1, 2), raw[..., 9:12]),  # the pixel's colour + a residual
            sh1=raw[..., 12:21].unflatten(-1, (3, 3)),
        )
        return gaussians, owner
