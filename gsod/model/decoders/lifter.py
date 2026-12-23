"""PixelLifter: the refine layers' read of view 0, deformable attention from 3D
points. Per head, each Gaussian's centre and learned offsets in its own frame (units of its scale,
turned by its rotation), projected into view 0; there, its pixel features (the model's ResUNet) and
rgb and its slot's ownership there (an input, not a gate: it sees every pixel)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.maps import ImageMaps
from gsod.model.layers import zero_
from gsod.structures import Gaussians, SceneFrame
from gsod.utils.rotations import quat_rotate

N_POINTS = 4  # learned points per head, besides the centre


def _sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)


def sample_own_pixels(points: torch.Tensor, maps: ImageMaps, frame: SceneFrame) -> torch.Tensor:
    """Each Gaussian's scene-frame points (B, K, G, M, 3), view 0's maps and frame -> at each point's view-0 pixel:
    [features, rgb, its slot's ownership] (B, K, G, M, C + 4); 0 outside the image."""
    b, k, g, m = points.shape[:4]
    h, w = frame.view0.image_size
    size = points.new_tensor([w, h])
    # Projected with their gradient (to the learned offsets; the Gaussians come in detached).
    uv = frame.view0.pixels(points)
    grid = ((uv + 0.5) / size * 2 - 1).flatten(1, 2)  # grid_sample's (B, N, M, 2)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    side = math.isqrt(maps.attn.shape[-1])
    attn = maps.attn[:, 1:].unflatten(-1, (side, side))  # the object slots' (B, K, s, s)
    own_slot = torch.arange(k, device=points.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    return torch.cat([sample(maps.features), sample(maps.image), ownership], -1).unflatten(1, (k, g))


class PixelLifter(nn.Module):
    """q -> what each Gaussian reads of view 0 (to add to q)."""

    def __init__(self, z_dim: int, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        # q -> per head, N_POINTS offsets (units of the Gaussian's scale, its frame) and the weights of
        # those and the centre.
        self.to_offsets = nn.Linear(d, n_heads * N_POINTS * 3)
        self.to_weights = nn.Linear(d, n_heads * (N_POINTS + 1))
        # Each point's [features, rgb, ownership, offset] -> its value, d / n_heads per head
        # (the offset's embedding, linear too, merged in: which side of the Gaussian it was read on).
        self.value = nn.Linear(z_dim + 7, d)
        self.out = nn.Linear(d, d)  # zero at first: the refine starts from the sketch
        with torch.no_grad():  # one sigma out along fixed directions (each head its own) at first
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(_sphere_directions(n_heads * N_POINTS).flatten())
        zero_(self.to_weights, self.out)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """The centre, then every head's points (..., 1 + h * N_POINTS, C) -> per head, the centre and its points
        (..., h, N_POINTS + 1, C)."""
        own = x[..., 1:, :].unflatten(-2, (self.n_heads, N_POINTS))
        return torch.cat([x[..., None, :1, :].expand(*own.shape[:-2], 1, -1), own], -2)

    def forward(self, q: torch.Tensor, gaussians: Gaussians, maps: ImageMaps, frame: SceneFrame) -> torch.Tensor:
        """q (B, K, G, d), the Gaussians it reads at (B, K, G, ...), view 0's maps and frame -> (B, K, G, d)."""
        g = gaussians.detach()  # no gradient to them
        h, per_head = self.n_heads, N_POINTS + 1
        local = self.to_offsets(q).unflatten(-1, (h * N_POINTS, 3))
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2)  # and the centre, read once for all heads
        quat = g.quat[..., None, :].expand(*local.shape[:-1], 4)
        points = g.mu[..., None, :] + quat_rotate(quat, g.scale[..., None, :] * local)
        samples = sample_own_pixels(points, maps, frame)  # (B, K, G, 1 + h * N_POINTS, C + 4)
        samples, local = self.split_heads(samples), self.split_heads(local)  # (B, K, G, h, per_head, .)
        x = torch.cat([samples, local], -1)
        w = self.value.weight.view(h, -1, x.shape[-1])  # each head its own value projection
        values = torch.einsum("...hmc,hdc->...hmd", x, w) + self.value.bias.view(h, 1, -1)
        weights = self.to_weights(q).unflatten(-1, (h, per_head)).softmax(-1)  # (B, K, G, h, per_head)
        return self.out((weights[..., None] * values).sum(-2).flatten(-2))
