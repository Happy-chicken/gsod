"""View 0 for the object decoder's cross-attention: PixelLifter, its U-Net features (full
resolution, once for every block); DeformableAttention, each Gaussian reading them (with rgb and
its slot's ownership) around itself. As GaussianFormer: the points are its centre and learned
offsets in the Gaussian's own frame (units of its scale, turned by its rotation), projected into
view 0."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.encoders import UNetEncoder
from gsod.utils.geometry import SceneFrame, project, quat_rotate, sphere_directions, view0_pixels

N_POINTS = 4  # learned points per head, besides the centre


def pixel_colours(mu: torch.Tensor, image: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3), view-0 image (B, 3, H, W) -> its colour at each point's
    view-0 pixel (B, N, 3), bilinear; the border colour outside the image."""
    h, w = image.shape[-2:]
    grid = ((view0_pixels(mu, frame) + 0.5) / image.new_tensor([w, h]) * 2 - 1)[:, :, None]  # (B, N, 1, 2)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


def sample_own_pixels(
    points: torch.Tensor,
    attn: torch.Tensor,
    enc: torch.Tensor,
    image: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Each Gaussian's scene-frame points (B, K, G, M, 3), slot attention maps (B, K, s, s), encoder
    map (B, C, H, W), view-0 image (B, 3, H, W) -> at each point's view-0 pixel: [features, rgb,
    its slot's ownership] (B, K, G, M, C + 4); 0 outside the image."""
    b, k, g, m = points.shape[:4]
    h, w = image_size
    size = points.new_tensor([w, h])
    # Projected with their gradient (to the learned offsets; the Gaussians come in detached).
    uv = project((points.flatten(1, 3) - frame.origin[:, None]) @ frame.rot, frame.intrinsics)
    grid = (uv.unflatten(1, (k * g, m)) + 0.5) / size * 2 - 1  # (B, N, M, 2)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=points.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    return torch.cat([sample(enc), sample(image), ownership], -1).unflatten(1, (k, g))


class DeformableAttention(nn.Module):
    """Deformable DETR's attention: per head, the Gaussian's centre and N_POINTS learned points,
    weights from q plus log of its slot's ownership there (softmax over the head's points: it reads
    its own slot's pixels); the value and output projections (both linear) merged into one linear
    on the heads' weighted samples."""

    def __init__(self, z_dim: int, d: int, n_heads: int, image_size: tuple[int, int]):
        super().__init__()
        self.n_heads, self.image_size = n_heads, tuple(image_size)
        self.to_offsets = nn.Linear(d, n_heads * N_POINTS * 3)  # units of the Gaussian's scale, its frame
        self.to_weights = nn.Linear(d, n_heads * (N_POINTS + 1))
        self.out = nn.Linear(n_heads * (z_dim + 4), d)  # sampled [features, rgb, ownership] -> q
        with torch.no_grad():  # one sigma out along fixed directions (each head its own) at first
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(sphere_directions(n_heads * N_POINTS).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()

    def forward(
        self,
        q: torch.Tensor,
        gaussians: dict[str, torch.Tensor],
        image: torch.Tensor,
        enc: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians' "mu", "scale", "quat" (B, K, G, ...), view 0 (B, 3, H, W),
        its PixelLifter features (B, C, H, W), the object slots' attention (B, K, s, s) -> (B*K, G, d)."""
        g = {name: gaussians[name].detach() for name in ("mu", "scale", "quat")}  # no gradient to the Gaussians
        shape, heads = g["mu"].shape[:2], (self.n_heads, N_POINTS + 1)
        local = self.to_offsets(q).unflatten(-1, (self.n_heads, N_POINTS, 3)).unflatten(0, shape)
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2).flatten(-3, -2)  # (B, K, G, M, 3)
        quat = g["quat"][..., None, :].expand(*local.shape[:-1], 4)
        points = g["mu"][..., None, :] + quat_rotate(quat, g["scale"][..., None, :] * local)
        samples = sample_own_pixels(points, attn, enc, image, frame, self.image_size).flatten(0, 1)
        samples = samples.unflatten(2, heads)  # (B*K, G, heads, N_POINTS + 1, C + 4)
        own = samples[..., -1].detach().clamp_min(1e-6).log()  # ownership 0 outside the image
        weights = (self.to_weights(q).unflatten(-1, heads) + own).softmax(-1)
        per_head = (weights[..., None] * samples).sum(-2)  # (B*K, G, heads, C + 4)
        return self.out(per_head.flatten(-2))


class PixelLifter(nn.Module):
    """View 0 (B, 3, H, W) -> U-Net features (B, C, H, W), full resolution."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.encoder = UNetEncoder(z_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)
