"""PixelLifter, the object decoder's lifting step: each sketch Gaussian reads view 0 around its
pixel (U-Net features, rgb, its slot's ownership, its depth relative to the aligned depth map;
deformable sampling, points outside the image or behind the camera masked out) -> a refined q,
which the object decoder decodes again (objects.py)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.encoders import UNetEncoder
from gsod.utils.geometry import SceneFrame, project

N_POINTS = 4  # points each Gaussian samples around its view-0 pixel
OFFSET_INIT = 0.1  # initial ring radius, units of the slot's box size projected at the Gaussian's depth
MIN_DEPTH = 1e-3  # in front of the camera (scene units)
MASKED = -1e4  # weight logit of a point outside the image or behind the camera


def sample_own_pixels(
    mu: torch.Tensor,
    offsets: torch.Tensor,
    unit: torch.Tensor,
    attn: torch.Tensor,
    enc: torch.Tensor,
    image: torch.Tensor,
    depth: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian centres mu (B, K, G, 3), offsets (B, K, G, M, 2) in units of the slot's box size unit
    (B, K) projected at the centre's depth, slot attention maps (B, K, s, s), encoder map (B, C, s, s),
    view-0 image (B, 3, H, W) and aligned depth (B, 1, H, W) -> at each centre's view-0 pixel + offsets:
    [features, rgb, its slot's ownership, depth relative to the depth map there (tanh, in box units)]
    (B, K, G, M, C + 5), 0 where invalid; valid (B, K, G, M): in the image, centre in front of the camera."""
    b, k, g, m = offsets.shape[:4]
    h, w = image_size
    size = mu.new_tensor([w, h])
    # Project the centres into view 0 (pixel centres at integers).
    cam = (mu.flatten(1, 2).detach() - frame.origin[:, None]) @ frame.rot  # (B, N, 3)
    uv, z = project(cam, frame.intrinsics), cam[..., 2]
    unit = unit.detach().repeat_interleave(g, 1)  # (B, N)
    unit_pix = frame.intrinsics[:, None, 0, 0] * unit / z.clamp_min(MIN_DEPTH)
    points = uv[:, :, None] + offsets.flatten(1, 2) * unit_pix[..., None, None]  # (B, N, M, 2)
    grid = (points + 0.5) / size * 2 - 1
    valid = (grid.abs() <= 1).all(-1) & (z[..., None] > MIN_DEPTH)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=mu.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    # Behind (> 0) or in front of (< 0) the surface the depth map sees there.
    rel = torch.tanh((z[..., None] - sample(depth)[..., 0]) / unit[..., None])[..., None]
    samples = torch.cat([sample(enc), sample(image), ownership, rel], -1) * valid[..., None]
    return samples.unflatten(1, (k, g)), valid.unflatten(1, (k, g))


class PixelLifter(nn.Module):
    """q (B*K, G, d) + what each Gaussian sees in view 0 -> refined q (B*K, G, d)."""

    def __init__(
        self,
        z_dim: int,
        d: int,
        input_size: int,
        image_size: tuple[int, int],
    ):
        super().__init__()
        self.input_size = input_size
        self.image_size = tuple(image_size)
        self.encoder = UNetEncoder(z_dim)  # pixel features, s x s
        # Sampled [features, rgb, ownership, relative depth, valid] -> q (zero at first).
        self.pixel_to_q = nn.Linear(z_dim + 6, d)
        nn.init.zeros_(self.pixel_to_q.weight)
        nn.init.zeros_(self.pixel_to_q.bias)
        # Deformable sampling: q -> N_POINTS offsets (box units) and their weights.
        self.to_offsets = nn.Linear(d, N_POINTS * 2)
        self.to_weights = nn.Linear(d, N_POINTS)
        angle = torch.arange(N_POINTS) * 2 * math.pi / N_POINTS
        with torch.no_grad():  # a ring at first: points that start equal would stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(OFFSET_INIT * torch.stack([angle.cos(), angle.sin()], -1).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()

    def forward(
        self,
        q: torch.Tensor,
        mu: torch.Tensor,
        unit: torch.Tensor,
        image: torch.Tensor,
        depth: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """q (B*K, G, d), Gaussian centres mu (B, K, G, 3), box sizes unit (B, K), view-0 image
        (B, 3, H, W) and aligned depth (B, 1, H, W), the object slots' attention (B, K, s*s)
        -> q + what each Gaussian sees (B*K, G, d)."""
        side = (self.input_size, self.input_size)
        enc = self.encoder(F.interpolate(image, size=side, mode="bilinear", align_corners=False))  # (B, C, s, s)
        attn = attn.unflatten(2, side)  # (B, K, s, s)
        shape = mu.shape[:2]
        offsets = self.to_offsets(q).unflatten(-1, (N_POINTS, 2)).unflatten(0, shape)  # (B, K, G, M, 2)
        samples, valid = sample_own_pixels(mu, offsets, unit, attn, enc, image, depth, frame, self.image_size)
        logits = self.to_weights(q).unflatten(0, shape).masked_fill(~valid, MASKED)
        weights = logits.softmax(-1) * valid  # all invalid: 0
        pixel_info = torch.cat([(weights[..., None] * samples).sum(-2), weights.sum(-1, keepdim=True)], -1)
        return q + self.pixel_to_q(pixel_info.flatten(0, 1))  # (B*K, G, C + 6)
