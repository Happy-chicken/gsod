"""The object decoder's refinement: each sketch Gaussian reads view 0 around its pixel and is
corrected, layer by layer, inside its slot's box.

    sample_view   at each Gaussian's view-0 pixel + offsets: [pixel features, rgb, its slot's
                  ownership, its depth relative to the aligned depth map]; points outside the image
                  or behind the camera are masked out
    ImageRead     deformable read (offsets and weights from the Gaussian's feature; offsets in units
                  of its box's size projected at its depth; the valid fraction as one more channel)
    RefineLayer   x += ImageRead(x, mu); x += SelfAttn(x + PE(t)); x += FFN(x), each adaLN-Zero
                  modulated by the slot; then u += STEP tanh(Linear(x)): t = tanh(u) is the
                  Gaussian's position in its box, so it never leaves the box (the editing handle)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.layers import mlp
from gsod.utils.geometry import SceneFrame, project

N_POINTS = 4  # points each Gaussian reads per layer
OFFSET_INIT = 0.1  # initial ring radius, units of the box size projected at the Gaussian's depth
MIN_DEPTH = 1e-3  # in front of the camera (scene units)
MASKED = -1e4  # weight logit of an invalid point
STEP = 0.5  # largest move per layer of u, the pre-tanh position in the box
PE_BANDS = 4


def sample_view(
    mu: torch.Tensor,
    offsets: torch.Tensor,
    unit: torch.Tensor,
    view: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian centres mu (B, K, G, 3), offsets (B, K, G, M, 2) in units of the slot's box size unit
    (B, K) projected at the centre's depth, view {"frame", "image_size", "enc" (B, C, s, s), "image"
    (B, 3, H, W), "depth" (B, 1, H, W), "attn" (B, K, s, s)} -> [features, rgb, its slot's ownership,
    depth relative to the depth map (tanh, box units)] (B, K, G, M, C + 5), 0 where invalid; valid
    (B, K, G, M): in the image, centre in front of the camera."""
    frame = view["frame"]
    b, k, g, m = offsets.shape[:4]
    h, w = view["image_size"]
    cam = (mu.flatten(1, 2).detach() - frame.origin[:, None]) @ frame.rot  # (B, N, 3)
    uv, z = project(cam, frame.intrinsics), cam[..., 2]
    unit = unit.detach().repeat_interleave(g, 1)  # (B, N)
    unit_pix = frame.intrinsics[:, None, 0, 0] * unit / z.clamp_min(MIN_DEPTH)
    points = uv[:, :, None] + offsets.flatten(1, 2) * unit_pix[..., None, None]  # (B, N, M, 2)
    grid = (points + 0.5) / mu.new_tensor([w, h]) * 2 - 1  # pixel centres at integers
    valid = (grid.abs() <= 1).all(-1) & (z[..., None] > MIN_DEPTH)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=mu.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(view["attn"]).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    # Behind (> 0) or in front of (< 0) the surface the depth map sees there.
    rel = torch.tanh((z[..., None] - sample(view["depth"])[..., 0]) / unit[..., None])[..., None]
    samples = torch.cat([sample(view["enc"]), sample(view["image"]), ownership, rel], -1) * valid[..., None]
    return samples.unflatten(1, (k, g)), valid.unflatten(1, (k, g))


class ImageRead(nn.Module):
    """x (B*K, G, d), centres (B, K, G, 3), box sizes (B, K), view -> what each Gaussian reads (B*K, G, d)."""

    def __init__(self, d: int, channels: int):
        super().__init__()
        self.to_offsets = nn.Linear(d, N_POINTS * 2)
        self.to_weights = nn.Linear(d, N_POINTS)
        self.to_value = nn.Linear(channels + 1, d)  # + the valid fraction
        angle = torch.arange(N_POINTS) * 2 * math.pi / N_POINTS
        with torch.no_grad():  # a ring at first: points that start equal would stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(OFFSET_INIT * torch.stack([angle.cos(), angle.sin()], -1).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()

    def forward(self, x: torch.Tensor, mu: torch.Tensor, unit: torch.Tensor, view: dict) -> torch.Tensor:
        shape = mu.shape[:2]
        offsets = self.to_offsets(x).unflatten(-1, (N_POINTS, 2)).unflatten(0, shape)  # (B, K, G, M, 2)
        samples, valid = sample_view(mu, offsets, unit, view)
        logits = self.to_weights(x).unflatten(0, shape).masked_fill(~valid, MASKED)
        weights = logits.softmax(-1) * valid  # all invalid: 0
        read = torch.cat([(weights[..., None] * samples).sum(-2), weights.sum(-1, keepdim=True)], -1)
        return self.to_value(read.flatten(0, 1))


def _fourier(x: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3 + 6 PE_BANDS)."""
    freqs = math.pi * 2.0 ** torch.arange(PE_BANDS, device=x.device, dtype=x.dtype)
    angles = (x[..., None] * freqs).flatten(-2)
    return torch.cat([x, angles.sin(), angles.cos()], -1)


class RefineLayer(nn.Module):
    """ImageRead, self-attention (+ PE of the position in the box), FFN, adaLN-Zero modulated by the
    slot; then the position in the box moves."""

    def __init__(self, d: int, n_heads: int, z_dim: int, channels: int):
        super().__init__()
        self.modulation = nn.Linear(z_dim, 9 * d)  # (shift, scale, gate) x 3 sub-layers
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.read = ImageRead(d, channels)
        self.pe = nn.Linear(3 + 6 * PE_BANDS, d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.mlp = mlp(d, 2 * d, d, act=nn.GELU)
        self.norm_step = nn.LayerNorm(d)
        self.to_step = nn.Linear(d, 3)
        for layer in (self.modulation, self.to_step):  # the identity at first
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self, x: torch.Tensor, u: torch.Tensor, mu: torch.Tensor, unit: torch.Tensor, z: torch.Tensor, view: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B*K, G, d), pre-tanh box positions u (B*K, G, 3), centres mu (B, K, G, 3), box sizes
        unit (B, K), slot vectors z (B*K, C) -> x, u."""
        mod = self.modulation(F.silu(z))[:, None].chunk(9, -1)

        def norm(y: torch.Tensor, i: int) -> torch.Tensor:
            return self.norm(y) * (1 + mod[3 * i + 1]) + mod[3 * i]

        x = x + mod[2] * self.read(norm(x, 0), mu.detach(), unit, view)
        h = norm(x, 1)
        pos = self.pe(_fourier(torch.tanh(u.detach())))
        x = x + mod[5] * self.self_attn(h + pos, h + pos, h, need_weights=False)[0]
        x = x + mod[8] * self.mlp(norm(x, 2))
        return x, u + STEP * torch.tanh(self.to_step(self.norm_step(x)))
