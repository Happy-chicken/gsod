"""Object decoder: slot -> a box on the floor (RegionHead) -> a Gaussian per cell of grids tiling it,
coarse then fine, each with its own render; opacity is gated by the slot's attention area (presence)."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.lifter import PixelLifter
from gsod.model.decoders.maps import ImageMaps
from gsod.model.layers import (
    FFN_RATIO,
    attend,
    logit,
    mlp,
    positional_encoding,
    shift_colour,
    zero_,
)
from gsod.structures import Gaussians, ObjectBox, SceneFrame
from gsod.structures.frame import FLOOR_HALF
from gsod.structures.gaussians import IDENTITY_QUAT

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Cells per box side, coarse and fine (the final ones).
COARSE_SIDE, FINE_SIDE = 8, 12
# How far a cell's Gaussian may move (cells); its opacity at first (low: up to a side's faint cells stack along
# a ray); frequency bands of the cells' position encoding.
CELL_JITTER, CELL_OPACITY, CELL_PE_BANDS = 0.5, 0.01, 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Attention heads; RegionHead MLP width.
N_HEADS, REGION_HIDDEN = 4, 64
# anchor_init weights tokens by attn ** this (lean to the stronger core).
_ANCHOR_SHARPNESS = 2.0
# A head's raw output per Gaussian: position, log scale, quat, opacity, rgb residual, sh1; where each starts.
_HEAD_SIZES = (3, 3, 4, 1, 3, 9)
_SCALE, _QUAT, _OPACITY, _SH1 = 3, 6, 10, 14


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
    # Attention-weighted mean, weights attn ** _ANCHOR_SHARPNESS normalised.
    p = (_ANCHOR_SHARPNESS * attn.clamp_min(1e-8).log()).softmax(dim=-1)
    return p @ points, p @ colours


def slot_presence(attn: torch.Tensor) -> torch.Tensor:
    """The object slots' attention (B, K, N) -> how present each is (B, K): its area / AREA_FULL, at most 1;
    no gradient."""
    return (attn.detach().mean(-1) / AREA_FULL).clamp(max=1.0)


class RegionHead(nn.Module):
    """Slots and their attention -> their boxes: anchor = anchor_init + shift along / across view 0's
    ray, half sizes; in units of BOX_INIT, zero at first (a box of half side BOX_INIT at anchor_init)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, REGION_HIDDEN, 5)  # shift along, shift across, log (ex, ey, ez)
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


# The cells: grids tiling the box, a Gaussian per cell; every level's through the same CellLayer and CellHead.
class Cells(NamedTuple):
    """A grid of side^3 cells tiling each box: their centres (side^3, 3) in box coordinates."""

    center: torch.Tensor
    side: int

    def footprint(self, box: ObjectBox) -> Gaussians:
        """Boxes (B, K) -> each cell's extent as a Gaussian (B, K, N, ...): at its centre, half a cell wide; where
        the lifter reads, not rendered."""
        mu = box.point_at(self.center)
        return Gaussians(
            mu=mu,
            scale=(box.half_spans()[..., None, :] / self.side).expand_as(mu),
            quat=mu.new_tensor(IDENTITY_QUAT).expand(*mu.shape[:-1], 4),
            opacity=mu.new_ones(mu.shape[:-1]),
        )


def cell_centers(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


def position_input(t: torch.Tensor, gaussians: Gaussians, box: ObjectBox) -> torch.Tensor:
    """Box coordinates t (B, K, N, 3) or (N, 3), the Gaussians (B, K, N, ...) -> [t, log(scale / box half size)]
    (B, K, N, 6), no gradient: what the position embedding sees."""
    size = (gaussians.scale / box.extent[..., None, :]).log()
    return torch.cat([t.expand_as(size), size], -1).detach()


class CellLayer(nn.Module):
    """q + what each cell reads of view 0 (PixelLifter) -> attention to the coarse cells, or among the cells
    themselves (positions embedded in queries and keys) -> FFN; pre-norm."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS)
        self.pos_embed = mlp(6, d, d)  # box coordinates (3), log(scale / box half size) (3)
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = mlp(d, FFN_RATIO * d, d, act=nn.GELU)

    def forward(
        self,
        q: torch.Tensor,
        cells: Cells,
        box: ObjectBox,
        maps: ImageMaps,
        frame: SceneFrame,
        coarse: tuple[torch.Tensor, torch.Tensor, Gaussians] | None = None,
    ) -> torch.Tensor:
        """The cells' q (B, K, N, d); coarse: the coarse cells' q (B, K, M, d), box coordinates (B, K, M, 3) and
        Gaussians (B, K, M, ...), None: the cells attend to themselves -> q (B, K, N, d)."""
        footprint = cells.footprint(box)
        q = q + self.lifter(q, footprint, maps, frame)
        pos = self.pos_embed(position_input(cells.center, footprint, box))
        if coarse is None:
            context, pos_context = q, pos
        else:
            context, t, gaussians = coarse
            pos_context = self.pos_embed(position_input(t, gaussians, box))
        kv = self.norm_kv(context)
        q = q + attend(self.attn, self.norm_q(q) + pos, kv + pos_context, kv)
        return q + self.mlp(self.norm_mlp(q))


class CellHead(nn.Module):
    """A cell's feature -> its Gaussian: kept within CELL_JITTER cells of the cell's centre, a cell wide at
    first, faint (CELL_OPACITY); colour: the slot's + a residual (no pixel copied)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, sum(_HEAD_SIZES))
        out = self.mlp[-1]
        with torch.no_grad():
            out.weight.mul_(0.1)
            out.weight[:_SCALE].zero_()  # at the cell's centre at first
            out.weight[_SH1:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[_QUAT : _QUAT + 4] = out.bias.new_tensor(IDENTITY_QUAT)
            out.bias[_OPACITY] = logit(CELL_OPACITY)

    def forward(
        self,
        q: torch.Tensor,
        cells: Cells,
        box: ObjectBox,
        colour: torch.Tensor,
        presence: torch.Tensor,
        frame: SceneFrame,
    ) -> tuple[Gaussians, torch.Tensor]:
        """The cells' q (B, K, N, d); the slots' boxes (B, K), colours (B, K, 3) and presence (B, K)
        -> Gaussians (B, K, N, ...), their box coordinates (B, K, N, 3)."""
        shift, log_scale, quat, opacity, rgb, sh1 = self.mlp(q).split(_HEAD_SIZES, -1)
        t = cells.center + CELL_JITTER * 2 / cells.side * torch.tanh(shift)
        mu = box.point_at(t)
        pixel = frame.view0.pixel_size(mu)[..., None]  # scale floor: a view-0 pixel
        half_cell = box.half_spans()[..., None, :] / cells.side
        gaussians = Gaussians(
            mu=mu,
            scale=pixel + half_cell * torch.exp(log_scale),
            quat=F.normalize(quat, dim=-1),
            opacity=torch.sigmoid(opacity[..., 0]) * presence[..., None],
            rgb=shift_colour(colour[..., None, :], rgb),  # the slot's colour + a residual
            sh1=sh1.unflatten(-1, (3, 3)),
        )
        return gaussians, t


class ObjectDecoder(nn.Module):
    """Object slots -> Gaussians, scene frame."""

    def __init__(self, z_dim: int, hidden_dim: int):
        super().__init__()
        d = hidden_dim
        self.region = RegionHead(z_dim)
        self.register_buffer("coarse_centers", cell_centers(COARSE_SIDE), persistent=False)
        self.register_buffer("fine_centers", cell_centers(FINE_SIDE), persistent=False)
        self.cell_embed = mlp(3 + 6 * CELL_PE_BANDS, d, d)  # a cell's position -> its q, with the slot's
        self.cell_slot = nn.Linear(z_dim, d)
        self.cell_layer = CellLayer(z_dim, d)
        self.cell_head = CellHead(d)

    def forward(
        self, slots: torch.Tensor, maps: ImageMaps, frame: SceneFrame
    ) -> tuple[list[Gaussians], ObjectBox, torch.Tensor]:
        """Object slots (B, K, C), view 0's maps and frame -> each stage's Gaussians (B, K, N, ...):
        [the coarse cells, the fine cells (the final ones)]; the boxes (B, K); the presence (B, K); scene frame."""
        box, colour = self.region(slots, maps, frame)
        presence = slot_presence(maps.attn[:, 1:])
        stages, coarse = [], None
        for cells in (Cells(self.coarse_centers, COARSE_SIDE), Cells(self.fine_centers, FINE_SIDE)):
            q = self.cell_embed(positional_encoding(cells.center, CELL_PE_BANDS)) + self.cell_slot(slots)[..., None, :]
            q = self.cell_layer(q, cells, box, maps, frame, coarse)
            gaussians, t = self.cell_head(q, cells, box, colour, presence, frame)
            stages.append(gaussians)
            coarse = (q, t, gaussians)
        return stages, box, presence
