"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. Stages     a layer and an ObjectHead -> Gaussians inside the box. The
                sketch: G of them from the slot alone (a SketchLayer: learned
                queries modulated by the slot, then self-attention, FFN). The
                refine: a RefineLayer (each Gaussian reads view 0's pixels around itself, with its
                slot's ownership as an input, not a gate; then self-attention, FFN); the head moves
                them by a residual on the box coordinates before tanh.
4. Grid       GRID_SIDE^3 cells tiling the box (SlotLifter's sample points, but fixed in the box):
                q from the cell's position and the slot; a GridLayer (each cell reads view 0 as
                above, then cross-attends to its slot's refine Gaussians), FFN; a GridHead: one Gaussian per
                cell, kept in its cell, about a cell wide, faint at first (GRID_OPACITY). Every place
                in the box has a Gaussian, so the views can grow shape anywhere.

Colour: the slot's colour + a residual from the Gaussian's feature; no pixel copied (view 0's pixels reach
it only through what the feature read).

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale =
one view-0 pixel + box mean half size / sqrt(G) x exp(raw) (G Gaussians tile the box); the grid's: a cell.
Opacity = sigmoid(raw) x presence (attention area / AREA_FULL, at most 1, no gradient):
the attention decides whether a slot shows.
"""

from __future__ import annotations

import math
from typing import Annotated as Shaped

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from gsod.model.decoders.background import FLOOR_HALF
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.layers import (
    FFN_RATIO,
    TransformerLayer,
    logit,
    mlp,
    positional_encoding,
    shift_colour,
)
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0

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


def init_attention_anchor(
    attn: Shaped[Tensor, "B K N"],
    colours: Shaped[Tensor, "B N 3"],
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[Shaped[Tensor, "B K 3"], Shaped[Tensor, "B K 3"]]:
    """Slots' attention, token colours, view 0's SceneFrames -> anchor_init on the floor, colour there;
    scene frame."""
    # Each token's view-0 ray, the tokens a side x side grid over the image.
    rays = frame.grid_rays(math.isqrt(attn.shape[-1]), image_size)
    # Where each ray meets the floor z = 0 (rays not going down stay at the camera), kept on the floor.
    t = (-frame.origin[..., 2:] / rays[..., 2].clamp(max=-1e-6)).clamp(min=0.0)
    xy = (frame.origin[..., None, :2] + t[..., None] * rays[..., :2]).clamp(-FLOOR_HALF, FLOOR_HALF)
    points = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1)
    # Attention-weighted mean, weights attn ** _ANCHOR_SHARPNESS normalised.
    p = (_ANCHOR_SHARPNESS * attn.clamp_min(1e-8).log()).softmax(dim=-1)
    return p @ points, p @ colours


class RegionHead(nn.Module):
    """Slots and their attention -> their boxes: anchor = anchor_init + shift along / across view 0's
    ray, half sizes; in units of BOX_INIT, zero at first (a box of half side BOX_INIT at anchor_init)."""

    def __init__(self, z_dim: int, image_size: tuple[int, int]):
        super().__init__()
        self.image_size = tuple(image_size)
        self.mlp = mlp(z_dim, REGION_HIDDEN, 5)  # shift along, shift across, log (ex, ey, ez)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(
        self,
        slots: Shaped[Tensor, "B K C"],
        attn: Shaped[Tensor, "B K N"],
        colours: Shaped[Tensor, "B N 3"],
        frame: SceneFrame,
    ) -> ObjectBox:
        """Object slots, their attention, token colours, view 0's SceneFrames -> the boxes; scene frame."""
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1).flatten(0, 1)  # camera -> anchor_init
        anchor_init = anchor_init.flatten(0, 1)
        raw = self.mlp(slots.flatten(0, 1))
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = BOX_INIT * raw[:, :2]
        return ObjectBox(
            anchor_init=anchor_init,
            anchor=anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across,
            extent=BOX_INIT * torch.exp(raw[:, 2:]),
            colour=colour.flatten(0, 1),
            presence=(attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            shape=tuple(slots.shape[:2]),
        )


class ObjectHead(nn.Module):
    """Gaussian feature -> one Gaussian; colour: the slot's + a residual (no pixel copied). The sketch's: its
    position from the feature alone."""

    opacity = 0.5  # at first

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            self.init_output(self.mlp[-1])

    def init_output(self, out: nn.Linear) -> None:
        """The output layer at first: small, identity rotation, view-independent, opacity self.opacity."""
        out.weight[3:].mul_(0.1)
        out.weight[14:].zero_()  # view-independent at first
        out.bias.zero_()
        out.bias[6] = 1.0  # identity quaternion (wxyz)
        out.bias[10] = logit(self.opacity)

    def forward(
        self, feat: Shaped[Tensor, "BK G d"], box: ObjectBox, frame: SceneFrame, prev=None
    ) -> tuple[Gaussians, Shaped[Tensor, "BK G 3"]]:
        """Features, prev (see position) -> Gaussians (leading dims B, K, G), p."""
        raw = self.mlp(feat)
        mu, p = self.position(raw[..., 0:3], box, prev)
        flat = mu.unflatten(0, (box.shape[0], -1)).flatten(1, 2)  # (B, K*G, 3)
        pixel = frame.pixel_size(flat).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + self.unit(box, mu.shape[1]) * torch.exp(raw[..., 3:6]),
            quat=F.normalize(raw[..., 6:10], dim=-1),
            opacity=torch.sigmoid(raw[..., 10]) * box.presence[:, None],
            rgb=shift_colour(box.colour[:, None], raw[..., 11:14]),  # the slot's colour + a residual
            sh1=raw[..., 14:23].unflatten(-1, (3, 3)),
        )
        return gaussians.map(box.per_scene), p

    def position(
        self, raw: Shaped[Tensor, "BK G 3"], box: ObjectBox, prev: None
    ) -> tuple[Shaped[Tensor, "BK G 3"], Shaped[Tensor, "BK G 3"]]:
        """raw: box coordinates before tanh -> centres, raw."""
        return box.point_at(torch.tanh(raw)), raw

    def unit(self, box: ObjectBox, g: int) -> Shaped[Tensor, "BK 1 1"]:
        """-> the scale unit: G Gaussians tile the box."""
        return box.extent.mean(-1)[:, None, None] / math.sqrt(g)


def box_grid(side: int) -> Shaped[Tensor, "side^3 3"]:
    """-> the centres of side^3 cells tiling [-1, 1]^3, box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


class RefineHead(ObjectHead):
    """The refine's head: moves the previous stage's Gaussians by a residual on their box coordinates before
    tanh (none at first)."""

    def init_output(self, out: nn.Linear) -> None:
        super().init_output(out)
        out.weight[:3].zero_()  # where the previous stage left them at first

    def position(
        self, raw: Shaped[Tensor, "BK G 3"], box: ObjectBox, prev: Shaped[Tensor, "BK G 3"]
    ) -> tuple[Shaped[Tensor, "BK G 3"], Shaped[Tensor, "BK G 3"]]:
        """prev: the previous stage's p -> centres, prev + raw."""
        p = prev + raw
        return box.point_at(torch.tanh(p)), p


class GridHead(RefineHead):
    """A cell's feature -> its Gaussian: kept within CELL_JITTER cells of the cell's centre, a cell wide at
    first, faint (GRID_OPACITY)."""

    opacity = GRID_OPACITY

    def position(
        self, raw: Shaped[Tensor, "BK G 3"], box: ObjectBox, prev: Shaped[Tensor, "G 3"]
    ) -> tuple[Shaped[Tensor, "BK G 3"], Shaped[Tensor, "BK G 3"]]:
        """prev: the cells' centres, box coordinates -> centres, box coordinates."""
        t = prev + CELL_JITTER * 2 / GRID_SIDE * torch.tanh(raw)
        return box.point_at(t), t

    def unit(self, box: ObjectBox, g: int) -> Shaped[Tensor, "BK 1 3"]:
        """-> half a cell along each axis."""
        return box.half_spans()[:, None] / GRID_SIDE


class SketchLayer(nn.Module):
    """The learned queries, modulated by the slot (adaLN, the slot's only way in: shift and scale
    of the queries' norm, zero at first) -> N_SKETCH_LAYERS TransformerLayers."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Linear(z_dim, 2 * d)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.layers = nn.ModuleList(TransformerLayer(d, N_HEADS) for _ in range(N_SKETCH_LAYERS))

    def forward(self, queries: Shaped[Tensor, "G d"], slot: Shaped[Tensor, "BK C"]) -> Shaped[Tensor, "BK G d"]:
        """Learned queries, slots -> each slot's queries."""
        shift, scale = self.modulation(slot)[:, None].chunk(2, -1)
        x = self.norm(queries) * (1 + scale) + shift
        for layer in self.layers:
            x = layer(x)
        return x


class RefineLayer(nn.Module):
    """q + what each Gaussian reads of view 0 (PixelLifter) -> a TransformerLayer
    whose self-attention knows where each Gaussian is (box coordinates, size against the box)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log(scale / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(
        self,
        q: Shaped[Tensor, "BK G d"],
        p: Shaped[Tensor, "BK G 3"],
        gaussians: Gaussians,
        box: ObjectBox,
        view: View0,
    ) -> Shaped[Tensor, "BK G d"]:
        """q; where the Gaussians start: p, box coordinates before tanh, and the Gaussians -> q."""
        q = q + self.lifter(q, gaussians, view)
        return self.layer(q, self.pos_embed(position_input(torch.tanh(p), gaussians, box)))


def position_input(t: Shaped[Tensor, "BK G 3"], gaussians: Gaussians, box: ObjectBox) -> Shaped[Tensor, "BK G 6"]:
    """Box coordinates t, the Gaussians -> [t, log(scale / box half size)], no gradient: what the position
    embeddings see."""
    size = (gaussians.scale.flatten(0, 1) / box.extent[:, None]).log()
    return torch.cat([t.expand_as(size), size], -1).detach()


class GridLayer(nn.Module):
    """q + what each cell reads of view 0 (PixelLifter) -> cross-attention to the slot's
    refine Gaussians (positions embedded in queries and keys) -> FFN; pre-norm. Linear in the number of cells."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # cells' and refine Gaussians' positions alike
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = mlp(d, FFN_RATIO * d, d, act=nn.GELU)

    def forward(
        self,
        q: Shaped[Tensor, "BK M d"],
        t: Shaped[Tensor, "M 3"],
        gaussians: Gaussians,
        box: ObjectBox,
        view: View0,
        refine_q: Shaped[Tensor, "BK G d"],
        refine_t: Shaped[Tensor, "BK G 3"],
        refine: Gaussians,
    ) -> Shaped[Tensor, "BK M d"]:
        """Cells: q, centres t in box coordinates, their Gaussians; the refine stage's q, t and Gaussians
        -> the cells' q."""
        q = q + self.lifter(q, gaussians, view)
        h, kv = self.norm_q(q), self.norm_kv(refine_q)
        pos = self.pos_embed(position_input(t, gaussians, box))
        pos_refine = self.pos_embed(position_input(refine_t, refine, box))
        q = q + self.cross_attn(h + pos, kv + pos_refine, kv, need_weights=False)[0]
        return q + self.mlp(self.norm_mlp(q))


class ObjectDecoder(nn.Module):
    """Object slots -> Gaussians, scene frame."""

    def __init__(
        self,
        z_dim: int,
        gaussians_per_slot: int,
        hidden_dim: int,
        image_size: tuple[int, int],
    ):
        super().__init__()
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d) * QUERY_STD)
        self.region = RegionHead(z_dim, image_size)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), ObjectHead(d)
        self.refine_layer, self.refine_head = RefineLayer(z_dim, d, image_size), RefineHead(d)
        self.register_buffer("grid", box_grid(GRID_SIDE), persistent=False)
        self.grid_embed = mlp(3 + 6 * GRID_PE_BANDS, d, d)  # a cell's position -> its q, with the slot's
        self.grid_slot = nn.Linear(z_dim, d)
        self.grid_layer = GridLayer(z_dim, d, image_size)
        self.grid_head = GridHead(d)

    def forward(
        self,
        slots: Shaped[Tensor, "B K C"],
        attn: Shaped[Tensor, "B K N"],
        colours: Shaped[Tensor, "B N 3"],
        frame: SceneFrame,
        image: Shaped[Tensor, "B 3 H W"],
        features: Shaped[Tensor, "B C h w"],
    ) -> tuple[list[Gaussians], ObjectBox]:
        """Object slots, their attention, token colours, view 0's SceneFrames, image and pixel features
        -> each stage's Gaussians (leading dims B, K, G): [the sketch, the refine, the grid (the final ones)];
        the boxes; scene frame."""
        side = math.isqrt(attn.shape[-1])
        box = self.region(slots, attn, colours, frame)
        slots = slots.flatten(0, 1)
        view = View0(image=image, features=features, attn=attn.unflatten(2, (side, side)), frame=frame)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, frame)
        q = self.refine_layer(q, p, sketch, box, view)
        refine, p_refine = self.refine_head(q, box, frame, p)
        cells = self.grid_cells(box)
        q_grid = self.grid_embed(positional_encoding(self.grid, GRID_PE_BANDS)) + self.grid_slot(slots)[:, None]
        q_grid = self.grid_layer(q_grid, self.grid, cells, box, view, q, torch.tanh(p_refine), refine)
        grid, _ = self.grid_head(q_grid, box, frame, self.grid)
        return [sketch, refine, grid], box

    def grid_cells(self, box: ObjectBox) -> Gaussians:
        """-> a Gaussian per cell (leading dims B, K, M): at its centre, half a cell wide, where they first read."""
        t = self.grid.expand(box.extent.shape[0], -1, -1)
        return Gaussians(
            mu=box.point_at(t),
            scale=(box.half_spans()[:, None] / GRID_SIDE).expand_as(t),
            quat=t.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(*t.shape[:2], 4),
            opacity=t.new_ones(t.shape[:2]),
        ).map(box.per_scene)
