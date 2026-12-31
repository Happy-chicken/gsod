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

AREA_FULL = 0.006  # attention area (fraction of tokens) at which a slot is fully present
BOX_INIT = 0.25  # box half side at first (units of R)
QUERY_STD = 2.0  # spread of the learned queries (how far apart Gaussians start)
N_HEADS, N_SKETCH_LAYERS = 4, 2
_HEAD_SIZES = (3, 3, 4, 1, 3, 9)  # a head's raw output: position, log scale, quat, opacity, rgb residual, sh1

GRID_SIDE, GRID_PE_BANDS = 8, 4  # coarse cells per box side; frequency bands of their position encoding
GRID_BOX_STDS, GRID_BOX_MIN = 2.5, 0.05  # its box: half sizes in std devs of the refine's positions, at least (R)
PASS_REACH = (-1.0, -0.5, 0.0, 0.5, 1.0)  # where a refine Gaussian passes: std devs along each of its axes
PASS_OPACITY = 0.1  # it counts above this share of the slot's highest opacity
N_CELLS = 512  # per slot, at most; all GRID_SIDE^3 coarse cells fit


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
    """Gaussian feature -> one Gaussian; colour: the slot's + a residual (no pixel copied). Each stage's head adds
    position: its raw output, the boxes, start (where the Gaussians start) -> centres, box coordinates."""

    opacity = 0.5  # at first
    moves_at_first = False  # False: the Gaussians are exactly at start at first

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, sum(_HEAD_SIZES))
        with torch.no_grad():
            out = self.mlp[-1]  # small, identity rotation, view-independent, opacity self.opacity at first
            position, *others, sh1 = out.weight.split(_HEAD_SIZES)
            if not self.moves_at_first:
                position.zero_()
            for weight in others:
                weight.mul_(0.1)
            sh1.zero_()
            out.bias.zero_()
            _, _, quat, opacity, _, _ = out.bias.split(_HEAD_SIZES)
            quat.copy_(quat.new_tensor(IDENTITY_QUAT))
            opacity.fill_(logit(self.opacity))

    def forward(
        self,
        feat: torch.Tensor,
        box: ObjectBox,
        colour: torch.Tensor,
        presence: torch.Tensor,
        frame: SceneFrame,
        start: torch.Tensor | Cells | None = None,
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B, K, G, d); the slots' boxes (B, K), colours (B, K, 3) and presence (B, K); start (None: none)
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


# Stage 3, the grid: the refine carried on to Gaussians on a regular grid, only where the refine is, denser where it
# draws the images worst. In order: a box about the refine (fit_box), the score of each coarse cell it passes through
# (cell_scores), those cells kept and the best split (choose_cells), a feature per cell, from the refine (GridLayer),
# a Gaussian per cell (GridHead).
def box_grid(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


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


def points_along(gaussians: Gaussians) -> torch.Tensor:
    """Gaussians (B, K, G, ...) -> points on each, PASS_REACH std devs from its centre along each of its axes
    (B, K, G, P, 3)."""
    mu = gaussians.mu
    eye = torch.eye(3, device=mu.device, dtype=mu.dtype).expand(*mu.shape, 3)
    axes = quat_rotate(gaussians.quat[..., None, :].expand(*mu.shape, 4), eye) * gaussians.scale[..., None]
    offsets = mu.new_tensor(PASS_REACH)[:, None, None] * axes[..., None, :, :]  # (B, K, G, reach, axis, 3)
    return mu[..., None, :] + offsets.flatten(-3, -2)


@torch.no_grad()
def cell_scores(refine: Gaussians, score: torch.Tensor, box: ObjectBox) -> torch.Tensor:
    """The refine's Gaussians (B, K, G, ...) and their scores (B, K, G) > 0, the grid's boxes (B, K) -> per coarse cell
    (B, K, M) the highest score of a Gaussian passing through it; 0: none passes, or only ones faint for the slot."""
    points = points_along(refine)
    score = score * (refine.opacity > PASS_OPACITY * refine.opacity.amax(-1, keepdim=True))
    score = score[..., None].expand(points.shape[:-1]).flatten(2)  # each point's Gaussian's
    t = box.coords(points.flatten(2, 3))
    inside = (t.abs() <= 1).all(-1)
    x, y, z = ((t + 1) / 2 * GRID_SIDE).long().clamp(0, GRID_SIDE - 1).unbind(-1)
    cell = (x * GRID_SIDE + y) * GRID_SIDE + z  # the one each point is in, box_grid's order
    return score.new_zeros(*score.shape[:2], GRID_SIDE**3).scatter_reduce(2, cell, score * inside, "amax")


class Cells(NamedTuple):
    """Every slot's cells, uneven in size, where its refine is: centres center (B, K, N, 3) and half sizes
    half (B, K, N, 1) in box coordinates; used (B, K, N): False for the room a slot does not need."""

    center: torch.Tensor
    half: torch.Tensor
    used: torch.Tensor


@torch.no_grad()
def choose_cells(scores: torch.Tensor, grid: torch.Tensor, octants: torch.Tensor) -> Cells:
    """cell_scores (B, K, M), the coarse cells' centres (M, 3), a cell's 8 children's offsets (8, 3) -> the Cells
    (B, K, N_CELLS): the cells passed through, those of highest score split into their 8 children, as many as fit."""
    more = len(octants) - 1  # Gaussians a split adds
    order = scores.argsort(-1, descending=True)  # (B, K, M)
    n_kept = (scores > 0).sum(-1, keepdim=True)
    n_split = torch.minimum((N_CELLS - n_kept) // more, n_kept)

    # The first n_kept: the kept cells, by score, whole or their first child; then the others of each one split.
    i = torch.arange(N_CELLS, device=grid.device)
    extra = i - n_kept  # (B, K, N_CELLS); < 0: a kept cell
    rank = torch.where(extra < 0, i, extra // more)
    child = torch.where(extra < 0, 0, extra % more + 1)
    split = (rank < n_split)[..., None]
    center = grid[order.gather(-1, rank)] + octants[child] * split
    return Cells(center, torch.where(split, 0.5 / GRID_SIDE, 1.0 / GRID_SIDE), i < n_kept + more * n_split)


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
        cells: Cells,
        box: ObjectBox,
        refine_q: torch.Tensor,
        refine: Gaussians,
    ) -> torch.Tensor:
        """The cells' q (B, K, N, d), the cells, the boxes (B, K); the refine stage's q (B, K, G, d) and Gaussians
        (B, K, G, ...) -> the cells' q (B, K, N, d)."""
        h, kv = self.norm_q(q), self.norm_kv(refine_q)
        half = box.half_spans()[..., None, :] * cells.half
        pos = self.pos_embed(position_input(cells.center, half, box))
        pos_refine = self.pos_embed(position_input(box.coords(refine.mu), refine.scale, box))
        q = q + attend(self.cross_attn, h + pos, kv + pos_refine, kv)
        return q + self.mlp(self.norm_mlp(q))


class GridHead(GaussianHead):
    """A cell's feature -> its Gaussian: its centre kept in the cell, a cell wide at first."""

    opacity = 0.01  # low: a box side's faint cells stack along a ray

    def position(self, raw: torch.Tensor, box: ObjectBox, start: Cells) -> tuple[torch.Tensor, torch.Tensor]:
        """start: the cells -> centres (B, K, G, 3), box coordinates."""
        t = start.center + start.half * torch.tanh(raw)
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
        self.score_head = mlp(d, d, 1)  # a refine Gaussian's q -> its score
        self.register_buffer("grid", box_grid(GRID_SIDE), persistent=False)
        self.register_buffer("octants", box_grid(2) / GRID_SIDE, persistent=False)  # a cell's children, from its centre
        self.grid_embed = mlp(4 + 6 * GRID_PE_BANDS, d, d)  # a cell's position and log half size -> its q
        self.grid_layer = GridLayer(d)
        self.grid_head = GridHead(d)

    def forward(
        self, slots: torch.Tensor, maps: ImageMaps, frame: SceneFrame
    ) -> tuple[list[Gaussians], torch.Tensor, ObjectBox, torch.Tensor]:
        """Object slots (B, K, C), view 0's maps and frame -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the refine, the grid (the final ones; opacity 0: no Gaussian, only room)]; the refine's
        scores (B, K, G) in (0, 1), high where more Gaussians are needed (learned by score_loss alone); the boxes
        the sketch and the refine are kept in (B, K); the presence (B, K); scene frame."""
        box, colour = self.region(slots, maps, frame)
        presence = (maps.attn[:, 1:].detach().mean(-1) / AREA_FULL).clamp(max=1.0)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, colour, presence, frame)

        q = self.refine_layer(q, p, sketch, box, maps, frame)
        refine, _ = self.refine_head(q, box, colour, presence, frame, p)

        score = torch.sigmoid(self.score_head(q.detach())[..., 0])

        grid_box = fit_box(refine)
        cells = choose_cells(cell_scores(refine, score, grid_box), self.grid, self.octants)
        q_grid = self.grid_embed(torch.cat([positional_encoding(cells.center, GRID_PE_BANDS), cells.half.log()], -1))
        q_grid = self.grid_layer(q_grid, cells, grid_box, q, refine)
        grid, _ = self.grid_head(q_grid, grid_box, colour, presence, frame, cells)
        grid = replace(grid, opacity=grid.opacity * cells.used)
        return [sketch, refine, grid], score, box, presence
