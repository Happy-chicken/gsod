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
                parents: a
                RefineLayer (each Gaussian reads its own slot's pixels in view 0
                around itself, then self-attention, FFN); the head moves them by
                a residual on the box coordinates before tanh.
4. Grid       GRID_SIDE^3 cells tiling the box (SlotLifter's sample points, but fixed in the box):
                q from the cell's position and the slot; a GridLayer (each cell reads view 0 as
                above, then cross-attends to its slot's parents), FFN; a GridHead: one Gaussian per
                cell, kept in its cell, about a cell wide, faint at first (GRID_OPACITY). Every place
                in the box has a Gaussian, so the views can grow shape anywhere.

As SlotLifter: colour from the slot alone (a ColourField of the slot and the box coordinates; view 0's
pixels only shape where Gaussians are and how opaque), and in training each Gaussian's read of view 0
is dropped with a probability cosine-annealed from LIFT_DROP to 0 over LIFT_DROP_SCENES scenes.

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale =
one view-0 pixel + box mean half size / sqrt(G) x exp(raw) (G Gaussians tile the box); the grid's: a cell.
Opacity = sigmoid(raw) x presence (attention area / AREA_FULL, at most 1, no gradient):
the attention decides whether a slot shows.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import FLOOR_HALF
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.layers import FFN_RATIO, TransformerLayer, logit, mlp, positional_encoding, shift_colour
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.schedule import cosine

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Probability a Gaussian's view-0 read is dropped at first; scenes it anneals to 0 over (as the slot noise).
LIFT_DROP, LIFT_DROP_SCENES = 0.99, 30000
# ColourField: hidden layers (SlotLifter's colour MLP's), frequency bands of the box coordinates.
COLOUR_LAYERS, COLOUR_PE_BANDS = 4, 6
# Grid cells per box side; how far a cell's Gaussian may move (cells); its opacity at first (low: up to
# GRID_SIDE faint cells stack along a ray); frequency bands of the cells' position encoding.
GRID_SIDE, CELL_JITTER, GRID_OPACITY, GRID_PE_BANDS = 12, 0.5, 0.01, 4
# The grid stage on or off (off: the parents are the final Gaussians).
GRID = False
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
    attn: torch.Tensor,
    colours: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """attn (B, K, N), token colours (B, N, 3), view 0's SceneFrames ->
    anchor_init on the floor, colour there (B, K, 3); scene frame."""
    # Each token's view-0 ray (B, N, 3), the tokens a side x side grid over the image.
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

    def forward(self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame) -> ObjectBox:
        """Object slots (B, K, C), their attention (B, K, N), token colours (B, N, 3), view 0's SceneFrames
        -> the boxes, slots flattened; scene frame."""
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


class ColourField(nn.Module):
    """Slots (B*K, C), box coordinates (B*K, G, 3) -> colour (the slot's + a residual) and SH1 (B*K, G, ...):
    from the slot and where the Gaussian is alone, not from view 0's pixels (SlotLifter's colour MLP)."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        layers, d_in = [], z_dim + 3 + 6 * COLOUR_PE_BANDS
        for _ in range(COLOUR_LAYERS):
            layers += [nn.Linear(d_in, d), nn.ReLU(True)]
            d_in = d
        self.net = nn.Sequential(*layers, nn.Linear(d, 12))  # colour residual (3), SH1 (9)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].weight[3:].zero_()  # view-independent at first
            self.net[-1].bias.zero_()

    def forward(self, slots: torch.Tensor, t: torch.Tensor, box: ObjectBox) -> tuple[torch.Tensor, torch.Tensor]:
        pe = positional_encoding(t.detach().flatten(0, 1), COLOUR_PE_BANDS).unflatten(0, t.shape[:2])
        raw = self.net(torch.cat([slots[:, None].expand(-1, t.shape[1], -1), pe], -1))
        return shift_colour(box.colour[:, None], raw[..., :3]), raw[..., 3:].unflatten(-1, (3, 3))


class ObjectHead(nn.Module):
    """Gaussian feature -> one Gaussian's shape (where, how big, how opaque); its colour from the ColourField."""

    def __init__(self, d_model: int, residual: bool = False, opacity: float = 0.5):
        """residual: the position starts where the previous stage left it; opacity: at first."""
        super().__init__()
        self.mlp = mlp(d_model, d_model, 11)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[:3].zero_()
            out.weight[3:].mul_(0.1)
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)
            out.bias[10] = logit(opacity)

    def forward(
        self, feat: torch.Tensor, box: ObjectBox, frame: SceneFrame, colour: ColourField, slots: torch.Tensor, prev=None
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B*K, G, d), the colour field and slots (B*K, C), prev (see position) -> Gaussians (B, K, G, ...), p."""
        raw = self.mlp(feat)
        mu, p, t = self.position(raw[..., 0:3], box, prev)
        rgb, sh1 = colour(slots, t, box)
        flat = mu.unflatten(0, (box.shape[0], -1)).flatten(1, 2)  # (B, K*G, 3)
        pixel = frame.pixel_size(flat).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + self.unit(box, mu.shape[1]) * torch.exp(raw[..., 3:6]),
            quat=F.normalize(raw[..., 6:10], dim=-1),
            opacity=torch.sigmoid(raw[..., 10]) * box.presence[:, None],
            rgb=rgb,
            sh1=sh1,
        )
        return gaussians.map(box.per_scene), p

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, G, 3), them, box coordinates."""
        p = raw if prev is None else prev + raw
        t = torch.tanh(p)
        return box.point_at(t), p, t

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> the scale unit (B*K, 1, 1): G Gaussians tile the box."""
        return box.extent.mean(-1)[:, None, None] / math.sqrt(g)


def box_grid(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


class GridHead(ObjectHead):
    """A cell's feature -> its Gaussian: kept within CELL_JITTER cells of the cell's centre, a cell wide at
    first, faint (GRID_OPACITY)."""

    def __init__(self, d_model: int):
        super().__init__(d_model, residual=True, opacity=GRID_OPACITY)

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor):
        """prev: the cells' centres (G, 3), box coordinates -> centres (B*K, G, 3), box coordinates (twice)."""
        t = prev + CELL_JITTER * 2 / GRID_SIDE * torch.tanh(raw)
        return box.point_at(t), t, t

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> half a cell along each axis (B*K, 1, 3)."""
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

    def forward(self, queries: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """Learned queries (G, d), slots (K, C) -> (K, G, d)."""
        shift, scale = self.modulation(slot)[:, None].chunk(2, -1)
        x = self.norm(queries) * (1 + scale) + shift
        for layer in self.layers:
            x = layer(x)
        return x


class RefineLayer(nn.Module):
    """q + what each Gaussian reads of its own slot in view 0 (PixelLifter) -> a TransformerLayer
    whose self-attention knows where each Gaussian is (box coordinates, size against the box)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log(scale / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(
        self, q: torch.Tensor, p: torch.Tensor, gaussians: Gaussians, box: ObjectBox, view: View0, keep
    ) -> torch.Tensor:
        """q (B*K, G, d); where the Gaussians start: p (B*K, G, 3), box coordinates before tanh, and
        the Gaussians (B, K, G, ...); keep: which reads count (see lift_keep) -> q (B*K, G, d)."""
        q = q + keep * self.lifter(q, gaussians, view)
        return self.layer(q, self.pos_embed(position_input(torch.tanh(p), gaussians, box)))


def position_input(t: torch.Tensor, gaussians: Gaussians, box: ObjectBox) -> torch.Tensor:
    """Box coordinates t (B*K, G, 3), the Gaussians (B, K, G, ...) -> [t, log(scale / box half size)]
    (B*K, G, 6), no gradient: what the position embeddings see."""
    size = (gaussians.scale.flatten(0, 1) / box.extent[:, None]).log()
    return torch.cat([t.expand_as(size), size], -1).detach()


class GridLayer(nn.Module):
    """q + what each cell reads of its own slot in view 0 (PixelLifter) -> cross-attention to the slot's
    parents (positions embedded in queries and keys) -> FFN; pre-norm. Linear in the number of cells."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # cells' and parents' positions alike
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
        view: View0,
        parents_q: torch.Tensor,
        parents_t: torch.Tensor,
        parents: Gaussians,
        keep,
    ) -> torch.Tensor:
        """Cells: q (B*K, M, d), centres t (M, 3) in box coordinates, their Gaussians (B, K, M, ...); the
        parents' q (B*K, G, d), t (B*K, G, 3) and Gaussians (B, K, G, ...); keep (see lift_keep) -> the cells'
        q (B*K, M, d)."""
        q = q + keep * self.lifter(q, gaussians, view)
        h, kv = self.norm_q(q), self.norm_kv(parents_q)
        pos = self.pos_embed(position_input(t, gaussians, box))
        pos_parents = self.pos_embed(position_input(parents_t, parents, box))
        q = q + self.cross_attn(h + pos, kv + pos_parents, kv, need_weights=False)[0]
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
        self.colour = ColourField(z_dim, d)
        # Probability a view-0 read is dropped (a tensor, so torch.compile does not recompile as it anneals).
        self.register_buffer("lift_drop", torch.tensor(LIFT_DROP), persistent=False)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), ObjectHead(d)
        self.parent_layer, self.parent_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)
        if GRID:
            self.register_buffer("grid", box_grid(GRID_SIDE), persistent=False)
            self.grid_embed = mlp(3 + 6 * GRID_PE_BANDS, d, d)  # a cell's position -> its q, with the slot's
            self.grid_slot = nn.Linear(z_dim, d)
            self.grid_layer = GridLayer(z_dim, d, image_size)
            self.grid_head = GridHead(d)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[list[Gaussians], ObjectBox]:
        """Object slots (B, K, C), their attention (B, K, N), token colours (B, N, 3), view 0's
        SceneFrames, image and pixel features (B, C', H, W) -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the parents, the grid (if GRID)], the final ones last; the boxes; scene frame."""
        side = math.isqrt(attn.shape[-1])
        box = self.region(slots, attn, colours, frame)
        slots = slots.flatten(0, 1)
        view = View0(image=image, features=features, attn=attn.unflatten(2, (side, side)), frame=frame)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, frame, self.colour, slots)
        q = self.parent_layer(q, p, sketch, box, view, self.lift_keep(q))
        parents, p_parents = self.parent_head(q, box, frame, self.colour, slots, p)
        if not GRID:
            return [sketch, parents], box
        cells = self.grid_cells(box)
        q_grid = self.grid_embed(positional_encoding(self.grid, GRID_PE_BANDS)) + self.grid_slot(slots)[:, None]
        keep = self.lift_keep(q_grid)
        q_grid = self.grid_layer(q_grid, self.grid, cells, box, view, q, torch.tanh(p_parents), parents, keep)
        grid, _ = self.grid_head(q_grid, box, frame, self.colour, slots, self.grid)
        return [sketch, parents, grid], box

    def anneal(self, scenes: int) -> None:
        """Cosine-anneal the drop probability of the view-0 reads by scenes seen."""
        self.lift_drop.fill_(cosine(scenes / LIFT_DROP_SCENES, LIFT_DROP, 0.0))

    def lift_keep(self, q: torch.Tensor):
        """q (B*K, G, d) -> which Gaussians' view-0 reads count (B*K, G, 1), in training; 1 in eval."""
        if not self.training:
            return 1.0
        return (torch.rand_like(q[..., :1]) >= self.lift_drop).to(q.dtype)

    def grid_cells(self, box: ObjectBox) -> Gaussians:
        """-> a Gaussian per cell (B, K, M, ...): at its centre, half a cell wide, where the cells first read."""
        t = self.grid.expand(box.extent.shape[0], -1, -1)
        return Gaussians(
            mu=box.point_at(t),
            scale=(box.half_spans()[:, None] / GRID_SIDE).expand_as(t),
            quat=t.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(*t.shape[:2], 4),
            opacity=t.new_ones(t.shape[:2]),
        ).map(box.per_scene)
