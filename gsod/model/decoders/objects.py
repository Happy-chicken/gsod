"""Object decoder: slot -> a box on the floor (RegionHead) -> Gaussians in it, in three stages
(sketch, refine, grid), each with its own render; the grid in a box of its own, fitted to the refine; opacity is gated
by the slot's attention area (presence)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.lifter import PixelLifter
from gsod.model.decoders.maps import ImageMaps
from gsod.model.layers import (
    FFN_RATIO,
    TransformerLayer,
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
from gsod.utils.rotations import quat_rotate

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Grid: coarse cells per box side (each a feature, and a Gaussian); those a refine Gaussian passes through split into
# 2 x 2 x 2 (a Gaussian each, from the cell's feature).
GRID_SIDE = 8
# The grid's box: half sizes in std devs of the refine's positions (sqrt(3) for an even spread; the rest: room for
# what it misses), at least (units of R).
GRID_BOX_STDS, GRID_BOX_MIN = 2.5, 0.05
# A refine Gaussian passes through the cells it has a point in, at these std devs along each of its axes; it counts
# if its opacity is above this share of the slot's highest.
SPLIT_OPACITY, SPLIT_REACH = 0.1, (-1.0, -0.5, 0.0, 0.5, 1.0)
# Cells split per slot, at most; the batch's room for them, a multiple of SPLIT_STEP (few shapes to compile).
MAX_SPLITS, SPLIT_STEP = 256, 32
# How far a cell's Gaussian may move (cells); its opacity at first (low: a box side's faint cells stack along a
# ray); frequency bands of the cells' position encoding.
CELL_JITTER, GRID_OPACITY, GRID_PE_BANDS = 0.5, 0.01, 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, the sketch's layers; RegionHead MLP width.
N_HEADS, N_SKETCH_LAYERS = 4, 2
REGION_HIDDEN = 64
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


# Stage 1, the sketch: the slot alone.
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
    """Gaussian feature -> one Gaussian; colour: the slot's + a residual (no pixel copied). Each stage's head says
    where from its start (position)."""

    opacity = 0.5  # at first
    moves_at_first = False  # False: the Gaussians are exactly at start at first

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, sum(_HEAD_SIZES))
        with torch.no_grad():
            self.init_output(self.mlp[-1])

    def init_output(self, out: nn.Linear) -> None:
        """The output layer at first: small, identity rotation, view-independent, opacity self.opacity."""
        if not self.moves_at_first:
            out.weight[:_SCALE].zero_()
        out.weight[_SCALE:].mul_(0.1)
        out.weight[_SH1:].zero_()  # view-independent at first
        out.bias.zero_()
        out.bias[_QUAT : _QUAT + 4] = out.bias.new_tensor(IDENTITY_QUAT)
        out.bias[_OPACITY] = logit(self.opacity)

    def forward(
        self,
        feat: torch.Tensor,
        box: ObjectBox,
        colour: torch.Tensor,
        presence: torch.Tensor,
        frame: SceneFrame,
        start: torch.Tensor | Cells | None = None,
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B, K, G, d); the slots' boxes (B, K), colours (B, K, 3) and presence (B, K); start (see position)
        -> Gaussians (B, K, G, ...), p (B, K, G, 3)."""
        raw_mu, log_scale, quat, opacity, rgb, sh1 = self.mlp(feat).split(_HEAD_SIZES, -1)
        mu, p = self.position(raw_mu, box, start)
        pixel = frame.view0.pixel_size(mu)[..., None]  # scale floor: a view-0 pixel

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + self.unit(box, mu.shape[2], start) * torch.exp(log_scale),
            quat=F.normalize(quat, dim=-1),
            opacity=torch.sigmoid(opacity[..., 0]) * presence[..., None],
            rgb=shift_colour(colour[..., None, :], rgb),  # the slot's colour + a residual
            sh1=sh1.unflatten(-1, (3, 3)),
        )
        return gaussians, p

    def position(
        self, raw: torch.Tensor, box: ObjectBox, start: torch.Tensor | Cells | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """raw (B, K, G, 3), the boxes (B, K), where the Gaussians start -> centres, box coordinates (B, K, G, 3)."""
        raise NotImplementedError

    def unit(self, box: ObjectBox, g: int, start: torch.Tensor | Cells | None) -> torch.Tensor:
        """-> the scale unit (B, K, 1, 1): G Gaussians tile the box."""
        return box.extent.mean(-1)[..., None, None] / math.sqrt(g)


class SketchHead(GaussianHead):
    """The sketch's head: positions from the feature alone."""

    moves_at_first = True

    def position(self, raw: torch.Tensor, box: ObjectBox, start: None) -> tuple[torch.Tensor, torch.Tensor]:
        """raw: box coordinates before tanh (B, K, G, 3) -> centres (B, K, G, 3), raw."""
        return box.point_at(torch.tanh(raw)), raw


# Stage 2, the refine: each Gaussian reads view 0.
def position_input(t: torch.Tensor, scale: torch.Tensor, box: ObjectBox) -> torch.Tensor:
    """Box coordinates t (B, K, G, 3) or (G, 3), scales (B, K, G, 3) -> [t, log(scale / box half size)]
    (B, K, G, 6), no gradient: what the position embeddings see."""
    size = (scale / box.extent[..., None, :]).log()
    return torch.cat([t.expand_as(size), size], -1).detach()


class RefineLayer(nn.Module):
    """q + what each Gaussian reads of view 0 (PixelLifter) -> a TransformerLayer
    whose self-attention knows where each Gaussian is (box coordinates, size against the box)."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log(scale / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        gaussians: Gaussians,
        box: ObjectBox,
        maps: ImageMaps,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """q (B, K, G, d); where the Gaussians start: p (B, K, G, 3), box coordinates before tanh, and
        the Gaussians (B, K, G, ...) -> q (B, K, G, d)."""
        q = q + self.lifter(q, gaussians, maps, frame)
        return self.layer(q, self.pos_embed(position_input(torch.tanh(p), gaussians.scale, box)))


class RefineHead(GaussianHead):
    """The refine's head: moves the previous stage's Gaussians by a residual on their box coordinates before
    tanh (none at first)."""

    def position(self, raw: torch.Tensor, box: ObjectBox, start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """start: the previous stage's p (B, K, G, 3) -> centres (B, K, G, 3), start + raw."""
        p = start + raw
        return box.point_at(torch.tanh(p)), p


# Stage 3, the grid: the refine carried on to Gaussians on a regular grid, denser where the refine is. In order:
# a box about the refine (fit_box), a feature per coarse cell (GridLayer), which cells the refine passes through
# (passing_opacity), those split (split_cells), a Gaussian per cell (GridHead).
def box_grid(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


def cell_at(t: torch.Tensor) -> torch.Tensor:
    """Box coordinates (..., 3) -> the coarse cell each point is in (...), its index in box_grid(GRID_SIDE)."""
    x, y, z = ((t + 1) / 2 * GRID_SIDE).long().clamp(0, GRID_SIDE - 1).unbind(-1)
    return (x * GRID_SIDE + y) * GRID_SIDE + z


@torch.no_grad()
def fit_box(refine: Gaussians) -> ObjectBox:
    """The refine's Gaussians (B, K, G, ...) -> the box about each slot's (B, K), from the opacity-weighted mean and
    std dev of their positions; no gradient: the grid cannot reshape it."""
    w = refine.opacity / refine.opacity.sum(-1, keepdim=True).clamp_min(1e-6)
    mean = (w[..., None] * refine.mu).sum(-2)
    std = (w[..., None] * (refine.mu - mean[..., None, :]).square()).sum(-2).sqrt()
    top = mean[..., 2:] + GRID_BOX_STDS * std[..., 2:]  # from the floor up
    extent = torch.cat([GRID_BOX_STDS * std[..., :2], 0.5 * top], -1)
    return ObjectBox(mean[..., :2], extent.clamp_min(GRID_BOX_MIN))


class GridLayer(nn.Module):
    """q -> cross-attention to the slot's refine Gaussians (positions embedded in queries and keys) -> FFN;
    pre-norm. Linear in the number of cells."""

    def __init__(self, d: int):
        super().__init__()
        self.pos_embed = mlp(6, d, d)  # cells' and refine Gaussians' positions alike
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = mlp(d, FFN_RATIO * d, d, act=nn.GELU)

    def forward(
        self,
        q: torch.Tensor,
        t: torch.Tensor,
        box: ObjectBox,
        refine_q: torch.Tensor,
        refine: Gaussians,
    ) -> torch.Tensor:
        """The coarse cells' q (B, K, M, d) and centres t (M, 3) in the boxes (B, K); the refine stage's q
        (B, K, G, d) and Gaussians (B, K, G, ...) -> the cells' q (B, K, M, d)."""
        h, kv = self.norm_q(q), self.norm_kv(refine_q)
        scale = (box.half_spans() / GRID_SIDE)[..., None, :].expand(*q.shape[:-1], 3)  # half a cell
        pos = self.pos_embed(position_input(t, scale, box))
        pos_refine = self.pos_embed(position_input(box.coords(refine.mu), refine.scale, box))
        q = q + attend(self.cross_attn, h + pos, kv + pos_refine, kv)
        return q + self.mlp(self.norm_mlp(q))


def points_along(gaussians: Gaussians) -> torch.Tensor:
    """Gaussians (B, K, G, ...) -> points on each, SPLIT_REACH std devs from its centre along each of its axes
    (B, K, G, P, 3)."""
    mu = gaussians.mu
    eye = torch.eye(3, device=mu.device, dtype=mu.dtype).expand(*mu.shape, 3)
    axes = quat_rotate(gaussians.quat[..., None, :].expand(*mu.shape, 4), eye) * gaussians.scale[..., None]
    offsets = mu.new_tensor(SPLIT_REACH)[:, None, None] * axes[..., None, :, :]  # (B, K, G, reach, axis, 3)
    return mu[..., None, :] + offsets.flatten(-3, -2)


@torch.no_grad()
def passing_opacity(refine: Gaussians, box: ObjectBox) -> torch.Tensor:
    """The refine's Gaussians (B, K, G, ...), the grid's boxes (B, K) -> per coarse cell (B, K, M) the highest opacity
    of a Gaussian passing through it; 0: none passes, or only ones faint for the slot."""
    points = points_along(refine)
    opacity = refine.opacity[..., None].expand(points.shape[:-1]).flatten(2)  # each point's Gaussian's
    t = box.coords(points.flatten(2, 3))
    inside = (t.abs() <= 1).all(-1)
    highest = opacity.new_zeros(*opacity.shape[:2], GRID_SIDE**3)
    highest = highest.scatter_reduce(2, cell_at(t), opacity * inside, "amax")
    passes = highest > SPLIT_OPACITY * highest.amax(-1, keepdim=True)
    return highest * passes


class Cells(NamedTuple):
    """Every slot's cells, uneven in size, tiling its box: centres center (B, K, N, 3) and half sizes half (B, K, N, 1)
    in box coordinates; source (B, K, N): the coarse cell each comes from; part (B, K, N): 0, all of it, or 1-8, which
    of its children; used (B, K, N): False for the room a slot does not need."""

    center: torch.Tensor
    half: torch.Tensor
    source: torch.Tensor
    part: torch.Tensor
    used: torch.Tensor

    def inherit(self, q: torch.Tensor) -> torch.Tensor:
        """The coarse cells' features (B, K, M, d) -> each cell's, its coarse cell's (B, K, N, d)."""
        return q.gather(2, self.source[..., None].expand(-1, -1, -1, q.shape[-1]))


@torch.compiler.disable  # how many cells depends on the data
@torch.no_grad()
def split_cells(passing: torch.Tensor, grid: torch.Tensor, parts: torch.Tensor) -> Cells:
    """passing_opacity (B, K, M), the coarse cells' centres (M, 3), the parts' offsets from them (9, 3) -> the Cells:
    a cell nothing passes through stays whole, the others become their 8 children."""
    # Which to split: the cells passed through, the most opaque first, up to MAX_SPLITS.
    passed = passing > 0
    most = int(passed.sum(-1).max())
    room = min(math.ceil(most / SPLIT_STEP) * SPLIT_STEP, MAX_SPLITS)  # the same for every slot of the batch
    cell = passing.topk(room, dim=-1).indices  # (B, K, room)
    chosen = passed.gather(-1, cell)  # False: room this slot does not need
    split = torch.zeros_like(passed).scatter(-1, cell, chosen)  # (B, K, M)

    # The split: every coarse cell, whole (part 0) or its first child (1); then the 7 other children (2-8) of each.
    first = torch.arange(len(grid), device=grid.device).expand_as(split)
    others = torch.arange(2, len(parts), device=grid.device)
    source = torch.cat([first, cell.repeat_interleave(len(others), -1)], -1)
    part = torch.cat([split.long(), others.repeat(room).expand(*cell.shape[:2], -1)], -1)
    used = torch.cat([torch.ones_like(split), chosen.repeat_interleave(len(others), -1)], -1)
    half = torch.where(part > 0, 0.5 / GRID_SIDE, 1.0 / GRID_SIDE)[..., None]
    return Cells(grid[source] + parts[part], half, source, part, used)


class GridHead(GaussianHead):
    """A cell's feature -> its Gaussian: kept within CELL_JITTER cells of the cell's centre, a cell wide at
    first, faint (GRID_OPACITY)."""

    opacity = GRID_OPACITY

    def position(self, raw: torch.Tensor, box: ObjectBox, start: Cells) -> tuple[torch.Tensor, torch.Tensor]:
        """start: the cells -> centres (B, K, G, 3), box coordinates."""
        t = start.center + CELL_JITTER * 2 * start.half * torch.tanh(raw)
        return box.point_at(t), t

    def unit(self, box: ObjectBox, g: int, start: Cells) -> torch.Tensor:
        """-> half a cell along each axis (B, K, G, 3)."""
        return box.half_spans()[..., None, :] * start.half


class ObjectDecoder(nn.Module):
    """Object slots -> Gaussians, scene frame."""

    def __init__(self, z_dim: int, gaussians_per_slot: int, hidden_dim: int):
        super().__init__()
        d = hidden_dim
        self.queries = nn.Parameter(torch.randn(gaussians_per_slot, d) * QUERY_STD)
        self.region = RegionHead(z_dim)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), SketchHead(d)
        self.refine_layer, self.refine_head = RefineLayer(z_dim, d), RefineHead(d)
        self.register_buffer("grid", box_grid(GRID_SIDE), persistent=False)
        # From a coarse cell's centre: to its own (part 0), to its children's (parts 1-8).
        self.register_buffer("parts", F.pad(box_grid(2) / GRID_SIDE, (0, 0, 1, 0)), persistent=False)
        self.grid_embed = mlp(3 + 6 * GRID_PE_BANDS, d, d)  # a coarse cell's position -> its q
        self.part_embed = nn.Embedding(len(self.parts), d)  # added to that q: which part of the cell a Gaussian is for
        self.grid_layer = GridLayer(d)
        self.grid_head = GridHead(d)

    def forward(
        self, slots: torch.Tensor, maps: ImageMaps, frame: SceneFrame
    ) -> tuple[list[Gaussians], ObjectBox, torch.Tensor]:
        """Object slots (B, K, C), view 0's maps and frame -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the refine, the grid (the final ones; opacity 0: no Gaussian, only room)]; the boxes
        the sketch and the refine are kept in (B, K); the presence (B, K); scene frame."""
        # Where each object is, its colour, how present it is.
        box, colour = self.region(slots, maps, frame)
        presence = slot_presence(maps.attn[:, 1:])

        # 1. The sketch: free Gaussians in the box, from the slot alone.
        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, colour, presence, frame)

        # 2. The refine: they read view 0 and move.
        q = self.refine_layer(q, p, sketch, box, maps, frame)
        refine, _ = self.refine_head(q, box, colour, presence, frame, p)

        # 3. The grid. A box about the refine:
        grid_box = fit_box(refine)
        # a feature per coarse cell, from the refine;
        q_cells = self.grid_embed(positional_encoding(self.grid, GRID_PE_BANDS)).expand(*presence.shape, -1, -1)
        q_cells = self.grid_layer(q_cells, self.grid, grid_box, q, refine)
        # which cells the refine passes through;
        passing = passing_opacity(refine, grid_box)
        # those split into 8;
        cells = split_cells(passing, self.grid, self.parts)
        # a Gaussian per cell, from its coarse cell's feature.
        q_grid = cells.inherit(q_cells) + self.part_embed(cells.part)
        grid, _ = self.grid_head(q_grid, grid_box, colour, presence, frame, cells)
        grid = replace(grid, opacity=grid.opacity * cells.used)
        return [sketch, refine, grid], box, presence
