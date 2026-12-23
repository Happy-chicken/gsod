"""Object decoder: slot -> a box on the floor (RegionHead) -> Gaussians in it, in three stages
(sketch, refine, grid), each with its own render; opacity is gated by the slot's attention area (presence)."""

from __future__ import annotations

import math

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

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Grid cells per box side; how far a cell's Gaussian may move (cells); its opacity at first (low: up to
# GRID_SIDE faint cells stack along a ray); frequency bands of the cells' position encoding.
GRID_SIDE, CELL_JITTER, GRID_OPACITY, GRID_PE_BANDS = 12, 0.5, 0.01, 4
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


class SketchHead(nn.Module):
    """Gaussian feature -> one Gaussian; colour: the slot's + a residual (no pixel copied). The sketch's: its
    position from the feature alone."""

    opacity = 0.5  # at first

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, sum(_HEAD_SIZES))
        with torch.no_grad():
            self.init_output(self.mlp[-1])

    def init_output(self, out: nn.Linear) -> None:
        """The output layer at first: small, identity rotation, view-independent, opacity self.opacity."""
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
        prev: torch.Tensor | None = None,
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B, K, G, d); the slots' boxes (B, K), colours (B, K, 3) and presence (B, K); prev (see position)
        -> Gaussians (B, K, G, ...), p (B, K, G, 3)."""
        raw_mu, log_scale, quat, opacity, rgb, sh1 = self.mlp(feat).split(_HEAD_SIZES, -1)
        mu, p = self.position(raw_mu, box, prev)
        pixel = frame.view0.pixel_size(mu)[..., None]  # scale floor: a view-0 pixel

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + self.unit(box, mu.shape[2]) * torch.exp(log_scale),
            quat=F.normalize(quat, dim=-1),
            opacity=torch.sigmoid(opacity[..., 0]) * presence[..., None],
            rgb=shift_colour(colour[..., None, :], rgb),  # the slot's colour + a residual
            sh1=sh1.unflatten(-1, (3, 3)),
        )
        return gaussians, p

    def position(
        self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """raw: box coordinates before tanh (B, K, G, 3) -> centres (B, K, G, 3), raw."""
        return box.point_at(torch.tanh(raw)), raw

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> the scale unit (B, K, 1, 1): G Gaussians tile the box."""
        return box.extent.mean(-1)[..., None, None] / math.sqrt(g)


# Stage 2, the refine: each Gaussian reads view 0.
def position_input(t: torch.Tensor, gaussians: Gaussians, box: ObjectBox) -> torch.Tensor:
    """Box coordinates t (B, K, G, 3) or (G, 3), the Gaussians (B, K, G, ...) -> [t, log(scale / box half size)]
    (B, K, G, 6), no gradient: what the position embeddings see."""
    size = (gaussians.scale / box.extent[..., None, :]).log()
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
        return self.layer(q, self.pos_embed(position_input(torch.tanh(p), gaussians, box)))


class RefineHead(SketchHead):
    """The refine's head: moves the previous stage's Gaussians by a residual on their box coordinates before
    tanh (none at first)."""

    def init_output(self, out: nn.Linear) -> None:
        super().init_output(out)
        out.weight[:_SCALE].zero_()  # where the previous stage left them at first

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """prev: the previous stage's p (B, K, G, 3) -> centres (B, K, G, 3), prev + raw."""
        p = prev + raw
        return box.point_at(torch.tanh(p)), p


# Stage 3, the grid: the refine carried on to a Gaussian per cell of the box.
def box_grid(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


def resample(q: torch.Tensor, t: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Gaussians' features q (B, K, G, d) at box coordinates t (B, K, G, 3) -> at the cells' centres grid (M, 3): the
    mean of those about a cell away, nearest most (B, K, M, d); no gradient to t."""
    cell = 2 / GRID_SIDE
    d2 = (grid[:, None] - t.detach()[..., None, :, :]).square().sum(-1)  # (B, K, M, G)
    return (-0.5 * d2 / cell**2).softmax(-1) @ q


class GridLayer(nn.Module):
    """q + what each cell reads of view 0 (PixelLifter) -> cross-attention to the slot's
    refine Gaussians (positions embedded in queries and keys) -> FFN; pre-norm. Linear in the number of cells."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS)
        self.pos_embed = mlp(6, d, d)  # cells' and refine Gaussians' positions alike
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = mlp(d, FFN_RATIO * d, d, act=nn.GELU)

    def forward(
        self,
        q: torch.Tensor,
        t: torch.Tensor,
        gaussians: Gaussians,
        box: ObjectBox,
        maps: ImageMaps,
        frame: SceneFrame,
        refine_q: torch.Tensor,
        refine_t: torch.Tensor,
        refine: Gaussians,
    ) -> torch.Tensor:
        """Cells: q (B, K, M, d), centres t (M, 3) in box coordinates, their Gaussians (B, K, M, ...); the
        refine stage's q (B, K, G, d), t (B, K, G, 3) and Gaussians (B, K, G, ...) -> the cells' q (B, K, M, d)."""
        q = q + self.lifter(q, gaussians, maps, frame)
        h, kv = self.norm_q(q), self.norm_kv(refine_q)
        pos = self.pos_embed(position_input(t, gaussians, box))
        pos_refine = self.pos_embed(position_input(refine_t, refine, box))
        q = q + attend(self.cross_attn, h + pos, kv + pos_refine, kv)
        return q + self.mlp(self.norm_mlp(q))


class GridHead(RefineHead):
    """A cell's feature -> its Gaussian: kept within CELL_JITTER cells of the cell's centre, a cell wide at
    first, faint (GRID_OPACITY)."""

    opacity = GRID_OPACITY

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """prev: the cells' centres (G, 3), box coordinates -> centres (B, K, G, 3), box coordinates."""
        t = prev + CELL_JITTER * 2 / GRID_SIDE * torch.tanh(raw)
        return box.point_at(t), t

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> half a cell along each axis (B, K, 1, 3)."""
        return box.half_spans()[..., None, :] / GRID_SIDE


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
        self.grid_embed = mlp(3 + 6 * GRID_PE_BANDS, d, d)  # a cell's position, added to the refine's q there
        self.grid_layer = GridLayer(z_dim, d)
        self.grid_head = GridHead(d)

    def forward(
        self, slots: torch.Tensor, maps: ImageMaps, frame: SceneFrame
    ) -> tuple[list[Gaussians], ObjectBox, torch.Tensor]:
        """Object slots (B, K, C), view 0's maps and frame -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the refine, the grid (the final ones)]; the boxes (B, K); the presence (B, K); scene frame."""
        box, colour = self.region(slots, maps, frame)
        presence = slot_presence(maps.attn[:, 1:])
        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, colour, presence, frame)
        q = self.refine_layer(q, p, sketch, box, maps, frame)
        refine, p_refine = self.refine_head(q, box, colour, presence, frame, p)
        t = torch.tanh(p_refine)
        q_grid = resample(q, t, self.grid) + self.grid_embed(positional_encoding(self.grid, GRID_PE_BANDS))
        cells = self.grid_cells(box)
        q_grid = self.grid_layer(q_grid, self.grid, cells, box, maps, frame, q, t, refine)
        grid, _ = self.grid_head(q_grid, box, colour, presence, frame, self.grid)
        return [sketch, refine, grid], box, presence

    def grid_cells(self, box: ObjectBox) -> Gaussians:
        """Boxes (B, K) -> a Gaussian per cell (B, K, M, ...): at its centre, half a cell wide, where the cells
        first read."""
        mu = box.point_at(self.grid)
        return Gaussians(
            mu=mu,
            scale=(box.half_spans()[..., None, :] / GRID_SIDE).expand_as(mu),
            quat=mu.new_tensor(IDENTITY_QUAT).expand(*mu.shape[:-1], 4),
            opacity=mu.new_ones(mu.shape[:-1]),
        )
