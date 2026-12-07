"""PixelLifter: the refine layers' read of view 0, Deformable DETR's attention on GaussianFormer's 3D
points. Per head, each Gaussian's centre and learned offsets in its own frame (units of its scale,
turned by its rotation), projected into view 0; there, its pixel features (the model's U-Net) and
rgb, gated by its slot's ownership: it reads only its own slot's pixels. In training a random share of the
parents read nothing (SlotLifter's masking, annealed to none): they learn to do without the view, as the
hidden ones must."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.structures import Gaussians, View0
from gsod.utils.schedule import cosine
from gsod.utils.geometry import quat_rotate, sphere_directions

N_POINTS = 4  # learned points per head, besides the centre
# Share of parents whose read is masked in training: cosine from MASK_START to 0 over MASK_SCENES scenes seen
# (~30% of a room_diverse run at 2 scenes a step: done as the opacity loss starts).
MASK_START, MASK_SCENES = 0.6, 30_000


def sample_own_pixels(points: torch.Tensor, view: View0, image_size: tuple[int, int]) -> torch.Tensor:
    """Each Gaussian's scene-frame points (B, K, G, M, 3), view 0 -> at each point's view-0 pixel:
    [features, rgb, its slot's ownership] (B, K, G, M, C + 4); 0 outside the image."""
    b, k, g, m = points.shape[:4]
    h, w = image_size
    size = points.new_tensor([w, h])
    # Projected with their gradient (to the learned offsets; the Gaussians come in detached).
    uv = view.frame.pixels(points.flatten(1, 3))
    grid = (uv.unflatten(1, (k * g, m)) + 0.5) / size * 2 - 1  # (B, N, M, 2)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=points.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(view.attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    return torch.cat([sample(view.features), sample(view.image), ownership], -1).unflatten(1, (k, g))


class PixelLifter(nn.Module):
    """q -> what each Gaussian reads of its own slot in view 0 (to add to q)."""

    def __init__(self, z_dim: int, d: int, n_heads: int, image_size: tuple[int, int], masked: bool = False):
        """masked: the read is randomly masked in training (the parents'; not the children's, the detail)."""
        super().__init__()
        self.masked = masked
        self.n_heads, self.image_size = n_heads, tuple(image_size)
        # q -> per head, N_POINTS offsets (units of the Gaussian's scale, its frame) and the weights of
        # those and the centre.
        self.to_offsets = nn.Linear(d, n_heads * N_POINTS * 3)
        self.to_weights = nn.Linear(d, n_heads * (N_POINTS + 1))
        # Each point's [ownership x (features, rgb), ownership, offset] -> its value, d / n_heads per head
        # (the offset's embedding, linear too, merged in: which side of the Gaussian it was read on).
        self.value = nn.Linear(z_dim + 7, d)
        self.out = nn.Linear(d, d)  # zero at first: the refine starts from the sketch
        # A tensor, so torch.compile does not recompile as it anneals.
        self.register_buffer("mask_ratio", torch.tensor(MASK_START), persistent=False)
        with torch.no_grad():  # one sigma out along fixed directions (each head its own) at first
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(sphere_directions(n_heads * N_POINTS).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def anneal(self, scenes: int) -> None:
        """Cosine-anneal the masked share by scenes seen."""
        self.mask_ratio.fill_(cosine(scenes / MASK_SCENES, MASK_START, 0.0))

    def forward(self, q: torch.Tensor, gaussians: Gaussians, view: View0) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians it reads at (B, K, G, ...), view 0 -> (B*K, G, d)."""
        g = gaussians.detach().map(lambda v: v.flatten(0, 1))  # no gradient to them
        h, shape, per_head = self.n_heads, gaussians.mu.shape[:2], N_POINTS + 1
        local = self.to_offsets(q).unflatten(-1, (h, N_POINTS, 3))
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2)  # and the centre: (B*K, G, h, per_head, 3)
        quat = g.quat[:, :, None, None].expand(*local.shape[:-1], 4)
        points = g.mu[:, :, None, None] + quat_rotate(quat, g.scale[:, :, None, None] * local)
        samples = sample_own_pixels(points.flatten(2, 3).unflatten(0, shape), view, self.image_size)
        samples = samples.flatten(0, 1).unflatten(2, (h, per_head))  # (B*K, G, h, per_head, C + 4)
        own = samples[..., -1:]
        x = torch.cat([own * samples[..., :-1], own, local], -1)
        w = self.value.weight.view(h, -1, x.shape[-1])  # each head its own value projection
        values = torch.einsum("...hmc,hdc->...hmd", x, w) + self.value.bias.view(h, 1, -1)
        weights = self.to_weights(q).unflatten(-1, (h, per_head)).softmax(-1)  # (B*K, G, h, per_head)
        read = self.out((weights[..., None] * values).sum(-2).flatten(-2))
        if self.training and self.masked:  # a masked Gaussian keeps its q alone
            read = read * (torch.rand_like(read[..., :1]) >= self.mask_ratio)
        return read
