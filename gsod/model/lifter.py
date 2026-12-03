"""PixelLifter: each object Gaussian reads view 0 around its pixel (U-Net features, rgb, its slot's
ownership; deformable sampling) -> a refined q, decoded on by the object decoder. One U-Net (full
resolution) for every block; each block its own sampler."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.encoders import UNetEncoder
from gsod.utils.geometry import SceneFrame, view0_pixels

N_POINTS = 4  # points each Gaussian samples around its view-0 pixel


def pixel_colours(mu: torch.Tensor, image: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3), view-0 image (B, 3, H, W) -> its colour at each point's
    view-0 pixel (B, N, 3), bilinear; the border colour outside the image."""
    h, w = image.shape[-2:]
    grid = ((view0_pixels(mu, frame) + 0.5) / image.new_tensor([w, h]) * 2 - 1)[:, :, None]  # (B, N, 1, 2)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


def sample_own_pixels(
    mu: torch.Tensor,
    offsets: torch.Tensor,
    attn: torch.Tensor,
    enc: torch.Tensor,
    image: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Gaussian centres mu (B, K, G, 3), offsets (B, K, G, M, 2) in pixels, slot attention maps
    (B, K, s, s), encoder map (B, C, H, W), view-0 image (B, 3, H, W) -> at each centre's view-0
    pixel + offsets: [features, rgb, its slot's ownership] (B, K, G, M, C + 4); 0 outside the image."""
    b, k, g, m = offsets.shape[:4]
    h, w = image_size
    size = mu.new_tensor([w, h])
    uv = view0_pixels(mu.flatten(1, 2), frame)  # (B, N, 2), pixel centres at integers
    points = uv[:, :, None] + offsets.flatten(1, 2)  # (B, N, M, 2)
    grid = (points + 0.5) / size * 2 - 1

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=mu.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    return torch.cat([sample(enc), sample(image), ownership], -1).unflatten(1, (k, g))


class PixelSampler(nn.Module):
    """One block's reading: q -> points around each Gaussian's view-0 pixel -> what it sees."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        # Sampled [features, rgb, ownership] -> q (zero at first).
        self.pixel_to_q = nn.Linear(z_dim + 4, d)
        nn.init.zeros_(self.pixel_to_q.weight)
        nn.init.zeros_(self.pixel_to_q.bias)
        # Deformable sampling: q -> N_POINTS offsets (px) and their weights.
        self.to_offsets = nn.Linear(d, N_POINTS * 2)
        self.to_weights = nn.Linear(d, N_POINTS)
        angle = torch.arange(N_POINTS) * 2 * math.pi / N_POINTS
        with torch.no_grad():  # a 1 px ring at first: points that start equal would stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(torch.stack([angle.cos(), angle.sin()], -1).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()


class PixelLifter(nn.Module):
    """q (B*K, G, d) + what each Gaussian sees in view 0 -> refined q (B*K, G, d)."""

    def __init__(
        self,
        z_dim: int,
        d: int,
        input_size: int,
        image_size: tuple[int, int],
        n_samplers: int,
    ):
        super().__init__()
        self.input_size = input_size
        self.image_size = tuple(image_size)
        self.encoder = UNetEncoder(z_dim)  # pixel features, full resolution
        self.samplers = nn.ModuleList(PixelSampler(z_dim, d) for _ in range(n_samplers))

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """View-0 image (B, 3, H, W) -> U-Net features (B, C, H, W), once for every block."""
        return self.encoder(image)

    def forward(
        self,
        sampler: PixelSampler,
        q: torch.Tensor,
        mu: torch.Tensor,
        image: torch.Tensor,
        enc: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """With sampler (one of self.samplers): q (B*K, G, d), Gaussian centres mu (B, K, G, 3),
        view-0 image (B, 3, H, W) and its encode(), the object slots' attention (B, K, s*s) -> q +
        what each Gaussian sees (B*K, G, d)."""
        side = (self.input_size, self.input_size)
        attn = attn.unflatten(2, side)  # (B, K, s, s)
        shape = mu.shape[:2]
        offsets = sampler.to_offsets(q).unflatten(-1, (N_POINTS, 2)).unflatten(0, shape)  # (B, K, G, M, 2)
        weights = sampler.to_weights(q).softmax(-1).unflatten(0, shape)  # (B, K, G, M)
        samples = sample_own_pixels(mu, offsets, attn, enc, image, frame, self.image_size)
        pixel_info = (weights[..., None] * samples).sum(-2).flatten(0, 1)  # (B*K, G, C + 4)
        return q + sampler.pixel_to_q(pixel_info)
