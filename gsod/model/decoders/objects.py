"""Object decoder: slot -> a box on the floor (RegionHead) -> Gaussians in it, from the slot alone (no read of
view 0); opacity is gated by the slot's presence."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.maps import ImageMaps
from gsod.model.layers import TransformerLayer, logit, mlp, shift_colour, zero_
from gsod.structures import Gaussians, ObjectBox, SceneFrame
from gsod.structures.frame import FLOOR_HALF
from gsod.structures.gaussians import IDENTITY_QUAT

BOX_INIT = 0.25  # box half side at first (units of R)
QUERY_STD = 2.0  # spread of the learned queries (how far apart Gaussians start)
N_HEADS, N_SKETCH_LAYERS = 4, 2
OPACITY_INIT = 0.5
_HEAD_SIZES = (3, 3, 4, 1, 3, 9)  # the head's raw output: position, log scale, quat, opacity, rgb residual, sh1


# The box.
def init_attention_anchor(
    attn: torch.Tensor,
    colours: torch.Tensor,
    frame: SceneFrame,
) -> tuple[torch.Tensor, torch.Tensor]:
    """attn (B, K, N), token colours (B, N, 3), view 0's SceneFrames ->
    anchor_init on the floor, colour there (B, K, 3); scene frame."""
    # Each token's view-0 ray (B, N, 3), the tokens a side x side grid over the image.
    rays = frame.view0.grid_rays(math.isqrt(attn.shape[-1]))
    origin = frame.view0.origin
    # Where each ray meets the floor z = 0 (rays not going down stay at the camera), kept on the floor.
    t = (-origin[..., 2:] / rays[..., 2].clamp(max=-1e-6)).clamp(min=0.0)
    xy = (origin[..., None, :2] + t[..., None] * rays[..., :2]).clamp(-FLOOR_HALF, FLOOR_HALF)
    points = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1)
    # Mean weighted by attention squared (leans to the stronger core).
    p = (2 * attn.clamp_min(1e-8).log()).softmax(dim=-1)
    return p @ points, p @ colours


class RegionHead(nn.Module):
    """Slots and their attention -> their boxes: anchor = anchor_init + shift along / across view 0's
    ray, half sizes; in units of BOX_INIT, zero at first (a box of half side BOX_INIT at anchor_init)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, z_dim, 5)  # shift along, shift across, log (ex, ey, ez)
        zero_(self.mlp[-1])

    def forward(self, slots: torch.Tensor, maps: ImageMaps, frame: SceneFrame) -> tuple[ObjectBox, torch.Tensor]:
        """Object slots (B, K, C), view 0's maps (their attention, colours) and frame -> the boxes (B, K) and the
        colour at each anchor_init (B, K, 3); scene frame."""
        anchor_init, colour = init_attention_anchor(maps.attn[:, 1:], maps.colours, frame)
        ray = F.normalize(anchor_init - frame.view0.origin[:, None], dim=-1)  # camera -> anchor_init
        raw = self.mlp(slots)
        along = F.normalize(ray[..., :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[..., 1], along[..., 0]], -1)
        shift = BOX_INIT * raw[..., :2]
        anchor = anchor_init[..., :2] + shift[..., :1] * along + shift[..., 1:] * across
        return ObjectBox(anchor, BOX_INIT * torch.exp(raw[..., 2:])), colour


# The Gaussians: the slot alone.
class SketchLayer(nn.Module):
    """The learned queries, modulated by the slot (adaLN, the slot's only way in: shift and scale
    of the queries' norm, zero at first) -> N_SKETCH_LAYERS TransformerLayers."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Linear(z_dim, 2 * d)
        zero_(self.modulation)
        self.layers = nn.ModuleList(TransformerLayer(d, N_HEADS) for _ in range(N_SKETCH_LAYERS))

    def forward(self, queries: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """Learned queries (G, d), slots (B, K, C) -> (B, K, G, d)."""
        shift, scale = self.modulation(slot)[..., None, :].chunk(2, -1)
        x = self.norm(queries) * (1 + scale) + shift
        for layer in self.layers:
            x = layer(x)
        return x


class GaussianHead(nn.Module):
    """Gaussian feature -> one Gaussian in its slot's box; colour: the slot's + a residual."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, sum(_HEAD_SIZES))
        with torch.no_grad():
            out = self.mlp[-1]  # small, identity rotation, view-independent, opacity OPACITY_INIT at first
            _, *others, sh1 = out.weight.split(_HEAD_SIZES)
            for weight in others:
                weight.mul_(0.1)
            sh1.zero_()
            out.bias.zero_()
            _, _, quat, opacity, _, _ = out.bias.split(_HEAD_SIZES)
            quat.copy_(quat.new_tensor(IDENTITY_QUAT))
            opacity.fill_(logit(OPACITY_INIT))

    def forward(
        self, feat: torch.Tensor, box: ObjectBox, colour: torch.Tensor, presence: torch.Tensor, frame: SceneFrame
    ) -> Gaussians:
        """feat (B, K, G, d); the slots' boxes (B, K), colours (B, K, 3) and presence (B, K) -> Gaussians
        (B, K, G, ...)."""
        position, log_scale, quat, opacity, rgb, sh1 = self.mlp(feat).split(_HEAD_SIZES, -1)
        mu = box.point_at(torch.tanh(position))
        pixel = frame.view0.pixel_size(mu)[..., None]  # scale floor: a view-0 pixel
        unit = box.extent.mean(-1)[..., None, None] / math.sqrt(mu.shape[2])  # G Gaussians tile the box
        return Gaussians(
            mu=mu,
            scale=pixel + unit * torch.exp(log_scale),
            quat=F.normalize(quat, dim=-1),
            opacity=torch.sigmoid(opacity[..., 0]) * presence[..., None],
            rgb=shift_colour(colour[..., None, :], rgb),
            sh1=sh1.unflatten(-1, (3, 3)),
        )


class ObjectDecoder(nn.Module):
    """Object slots -> Gaussians, scene frame."""

    def __init__(self, z_dim: int, gaussians_per_slot: int, hidden_dim: int):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(gaussians_per_slot, hidden_dim) * QUERY_STD)
        self.region = RegionHead(z_dim)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, hidden_dim), GaussianHead(hidden_dim)

    def forward(
        self, slots: torch.Tensor, presence: torch.Tensor, maps: ImageMaps, frame: SceneFrame
    ) -> tuple[Gaussians, ObjectBox]:
        """Object slots (B, K, C) and their presence (B, K), view 0's maps and frame -> Gaussians
        (B, K, G, ...), the boxes (B, K); scene frame."""
        box, colour = self.region(slots, maps, frame)
        return self.sketch_head(self.sketch_layer(self.queries, slots), box, colour, presence, frame), box
