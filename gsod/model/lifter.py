"""PixelLifter: each object Gaussian reads view 0 around its pixel (U-Net features, rgb, its slot's
ownership; deformable sampling) -> a refined q, decoded on by the object decoder. One U-Net (full
resolution) for every block; each block its own sampler. As GaussianFormer: the points are its
centre and learned offsets in the Gaussian's own frame (units of its scale, turned by its
rotation), projected into view 0; weights from q."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.encoders import UNetEncoder
from gsod.utils.geometry import SceneFrame, project, quat_rotate, sphere_directions, view0_pixels

N_POINTS = 4  # learned points each Gaussian samples besides its centre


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


class PixelSampler(nn.Module):
    """One block's reading: q -> points around each Gaussian's view-0 pixel -> what it sees."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        # Sampled [features, rgb, ownership] -> q (zero at first).
        self.pixel_to_q = nn.Linear(z_dim + 4, d)
        nn.init.zeros_(self.pixel_to_q.weight)
        nn.init.zeros_(self.pixel_to_q.bias)
        # Deformable sampling: q -> N_POINTS offsets (units of the Gaussian's scale, its frame) and
        # the weights of those and its centre.
        self.to_offsets = nn.Linear(d, N_POINTS * 3)
        self.to_weights = nn.Linear(d, N_POINTS + 1)
        with torch.no_grad():  # one sigma out along fixed directions at first: points that start equal stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(sphere_directions(N_POINTS).flatten())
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
        gaussians: dict[str, torch.Tensor],
        image: torch.Tensor,
        enc: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """With sampler (one of self.samplers): q (B*K, G, d), the Gaussians' "mu", "scale", "quat"
        (B, K, G, ...), view-0 image (B, 3, H, W) and its encode(), the object slots' attention
        (B, K, s*s) -> q + what each Gaussian sees (B*K, G, d)."""
        side = (self.input_size, self.input_size)
        attn = attn.unflatten(2, side)  # (B, K, s, s)
        g = {name: gaussians[name].detach() for name in ("mu", "scale", "quat")}  # no gradient to the Gaussians
        shape = g["mu"].shape[:2]
        local = sampler.to_offsets(q).unflatten(-1, (N_POINTS, 3)).unflatten(0, shape)  # (B, K, G, N_POINTS, 3)
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2)  # and the centre: M = N_POINTS + 1
        quat = g["quat"][..., None, :].expand(*local.shape[:-1], 4)
        points = g["mu"][..., None, :] + quat_rotate(quat, g["scale"][..., None, :] * local)  # (B, K, G, M, 3)
        weights = sampler.to_weights(q).softmax(-1).unflatten(0, shape)  # (B, K, G, M)
        samples = sample_own_pixels(points, attn, enc, image, frame, self.image_size)
        pixel_info = (weights[..., None] * samples).sum(-2).flatten(0, 1)  # (B*K, G, C + 4)
        return q + sampler.pixel_to_q(pixel_info)
