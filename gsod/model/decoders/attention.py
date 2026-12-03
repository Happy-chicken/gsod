"""The object decoder's layers: DiT blocks on the Gaussians, conditioned on their slot
(adaLN-Zero), whose cross-attention reads view 0 around each Gaussian (Deformable DETR's attention;
as GaussianFormer, the points are its centre and learned offsets in the Gaussian's own frame, units
of its scale, turned by its rotation, projected into view 0)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.layers import mlp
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
        features: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians' "mu", "scale", "quat" (B, K, G, ...), view 0 (B, 3, H, W),
        its pixel features (B, C, H, W), the object slots' attention (B, K, s, s) -> (B*K, G, d)."""
        g = {name: gaussians[name].detach() for name in ("mu", "scale", "quat")}  # no gradient to the Gaussians
        shape, heads = g["mu"].shape[:2], (self.n_heads, N_POINTS + 1)
        local = self.to_offsets(q).unflatten(-1, (self.n_heads, N_POINTS, 3)).unflatten(0, shape)
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2).flatten(-3, -2)  # (B, K, G, M, 3)
        quat = g["quat"][..., None, :].expand(*local.shape[:-1], 4)
        points = g["mu"][..., None, :] + quat_rotate(quat, g["scale"][..., None, :] * local)
        samples = sample_own_pixels(points, attn, features, image, frame, self.image_size).flatten(0, 1)
        samples = samples.unflatten(2, heads)  # (B*K, G, heads, N_POINTS + 1, C + 4)
        own = samples[..., -1].detach().clamp_min(1e-6).log()  # ownership 0 outside the image
        weights = (self.to_weights(q).unflatten(-1, heads) + own).softmax(-1)
        per_head = (weights[..., None] * samples).sum(-2)  # (B*K, G, heads, C + 4)
        return self.out(per_head.flatten(-2))


class DecoderLayer(nn.Module):
    """A DiT block conditioned on the slot (adaLN-Zero): self-attention among the Gaussians,
    cross-attention to view 0 (if given), FFN. Each sublayer: pre-norm, shifted and scaled by the
    slot; its output gated by the slot (gate 0 at first, so the block starts as the identity).
    With the cross-attention, the self-attention's queries and keys also get an embedding of where
    each Gaussian is (DAB-DETR's positional queries)."""

    def __init__(self, d_model: int, n_heads: int, z_dim: int, cross_attn: DeformableAttention | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cross_attn = cross_attn
        if cross_attn is not None:  # box coordinates (3) and log scale / box half size (3) -> d
            self.pos_embed = mlp(6, d_model, d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)
        self.sublayers = 2 if cross_attn is None else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(z_dim, self.sublayers * 3 * d_model))  # shift, scale, gate
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self, q: torch.Tensor, slot: torch.Tensor, view: dict | None = None, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """q (K, G, d), slots (K, C); with the cross-attention, view: its inputs besides q, and pos
        (K, G, 6): where each Gaussian is (see ObjectBlock) -> (K, G, d)."""
        mod = self.modulation(slot)[:, None].chunk(3 * self.sublayers, -1)

        def sublayer(i: int, q: torch.Tensor, f) -> torch.Tensor:
            shift, scale, gate = mod[3 * i : 3 * i + 3]
            return q + gate * f(self.norm(q) * (1 + scale) + shift)

        def self_attention(x: torch.Tensor) -> torch.Tensor:
            qk = x if pos is None else x + self.pos_embed(pos)
            return self.self_attn(qk, qk, x, need_weights=False)[0]

        q = sublayer(0, q, self_attention)
        if self.cross_attn is not None:
            q = sublayer(1, q, lambda x: self.cross_attn(x, **view))
        return sublayer(self.sublayers - 1, q, self.mlp)
