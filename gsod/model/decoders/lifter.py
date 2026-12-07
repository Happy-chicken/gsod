"""PixelLifter: the refine layers' read of view 0, Deformable DETR's attention on GaussianFormer's 3D
points. Per head, each Gaussian's centre and learned offsets in its own frame (units of its scale,
turned by its rotation), projected into view 0; there, its pixel features (the model's U-Net) and
rgb, gated by its slot's ownership and its own visibility in view 0 (self-occlusion): it reads only
its own slot's pixels, and only where it is not behind the slot's other Gaussians."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.occlusion import transmittance
from gsod.structures import Gaussians, SceneFrame, View0
from gsod.utils.geometry import project, quat_rotate, sphere_directions, view0_pixels

N_POINTS = 4  # learned points per head, besides the centre


def pixel_colours(mu: torch.Tensor, image: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3), view-0 image (B, 3, H, W) -> its colour at each point's
    view-0 pixel (B, N, 3), bilinear; the border colour outside the image."""
    h, w = image.shape[-2:]
    grid = ((view0_pixels(mu, frame) + 0.5) / image.new_tensor([w, h]) * 2 - 1)[:, :, None]  # (B, N, 1, 2)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


def sample_own_pixels(
    points: torch.Tensor, visible: torch.Tensor, view: View0, image_size: tuple[int, int]
) -> torch.Tensor:
    """Each Gaussian's scene-frame points (B, K, G, M, 3), its centre's view-0 visibility (B, K, G) -> at each
    point's view-0 pixel: [features, rgb, its slot's ownership x visibility] (B, K, G, M, C + 4);
    0 outside the image."""
    b, k, g, m = points.shape[:4]
    h, w = image_size
    size, frame = points.new_tensor([w, h]), view.frame
    # Projected with their gradient (to the learned offsets; the Gaussians come in detached).
    uv = project((points.flatten(1, 3) - frame.origin[:, None]) @ frame.rot, frame.intrinsics)
    grid = (uv.unflatten(1, (k * g, m)) + 0.5) / size * 2 - 1  # (B, N, M, 2)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=points.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(view.attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    ownership = ownership * visible.flatten(1)[..., None, None]
    return torch.cat([sample(view.features), sample(view.image), ownership], -1).unflatten(1, (k, g))


class PixelLifter(nn.Module):
    """q -> what each Gaussian reads of its own slot in view 0 (to add to q)."""

    def __init__(self, z_dim: int, d: int, n_heads: int, image_size: tuple[int, int]):
        super().__init__()
        self.n_heads, self.image_size = n_heads, tuple(image_size)
        # q -> per head, N_POINTS offsets (units of the Gaussian's scale, its frame) and the weights of
        # those and the centre.
        self.to_offsets = nn.Linear(d, n_heads * N_POINTS * 3)
        self.to_weights = nn.Linear(d, n_heads * (N_POINTS + 1))
        # Each point's [ownership x (features, rgb), ownership, offset] -> its value, d / n_heads per head
        # (the offset's embedding, linear too, merged in: which side of the Gaussian it was read on).
        self.value = nn.Linear(z_dim + 7, d)
        self.out = nn.Linear(d, d)  # zero at first: the refine starts from the sketch
        with torch.no_grad():  # one sigma out along fixed directions (each head its own) at first
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(sphere_directions(n_heads * N_POINTS).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, q: torch.Tensor, gaussians: Gaussians, view: View0) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians it reads at (B, K, G, ...), view 0 -> (B*K, G, d)."""
        g = gaussians.detach().map(lambda v: v.flatten(0, 1))  # no gradient to them
        h, shape, per_head = self.n_heads, gaussians.mu.shape[:2], N_POINTS + 1
        # Self-occlusion: light from each centre to view 0's camera through the slot's other Gaussians.
        to_camera = F.normalize(view.frame.origin.repeat_interleave(shape[1], 0)[:, None] - g.mu, dim=-1)
        visible = transmittance(g, to_camera[:, :, None])[..., 0].unflatten(0, shape)  # (B, K, G)
        local = self.to_offsets(q).unflatten(-1, (h, N_POINTS, 3))
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2)  # and the centre: (B*K, G, h, per_head, 3)
        quat = g.quat[:, :, None, None].expand(*local.shape[:-1], 4)
        points = g.mu[:, :, None, None] + quat_rotate(quat, g.scale[:, :, None, None] * local)
        samples = sample_own_pixels(points.flatten(2, 3).unflatten(0, shape), visible, view, self.image_size)
        samples = samples.flatten(0, 1).unflatten(2, (h, per_head))  # (B*K, G, h, per_head, C + 4)
        own = samples[..., -1:]
        x = torch.cat([own * samples[..., :-1], own, local], -1)
        w = self.value.weight.view(h, -1, x.shape[-1])  # each head its own value projection
        values = torch.einsum("...hmc,hdc->...hmd", x, w) + self.value.bias.view(h, 1, -1)
        weights = self.to_weights(q).unflatten(-1, (h, per_head)).softmax(-1)  # (B*K, G, h, per_head)
        return self.out((weights[..., None] * values).sum(-2).flatten(-2))
