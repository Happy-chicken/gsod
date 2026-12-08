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
4. Relocate   CHILDREN_PER_PARENT x G children shared evenly among the live parents (opacity
                before presence above DEAD_OPACITY; as 3DGS-MCMC, only the dead are moved): dead
                parents (hidden, unseen: the opacity loss) get none. A parent's r-th child:
                ceil(r / CHILD_DIRECTIONS) parent sigmas out along a fixed direction, in box
                coordinates before tanh (r = 0 on the parent); q: the parent's + a rank embedding.
                Then the children's stage: a ChildLayer (each child reads view 0 as above, then
                cross-attends to its slot's parents, not to the other children: linear in their
                number), FFN; colour from view 0's pixels.

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale =
one view-0 pixel + box mean half size / sqrt(G) x exp(raw) (G Gaussians tile the box).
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
from gsod.model.layers import FFN_RATIO, TransformerLayer, mlp, shift_colour
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.geometry import quat_rotate, sphere_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Children per parent on average; directions a parent's children go out along (shells past that).
CHILDREN_PER_PARENT, CHILD_DIRECTIONS = 16, 8
# Opacity (before presence) at or below which a parent is dead and gets no children (3DGS-MCMC's).
DEAD_OPACITY = 0.005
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


def pixel_colours(mu: torch.Tensor, image: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3), view-0 image (B, 3, H, W) -> its colour at each point's
    view-0 pixel (B, N, 3), bilinear; the border colour outside the image."""
    h, w = image.shape[-2:]
    grid = ((frame.pixels(mu.detach()) + 0.5) / image.new_tensor([w, h]) * 2 - 1)[:, :, None]  # (B, N, 1, 2)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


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


class ObjectHead(nn.Module):
    """Gaussian feature -> one Gaussian."""

    def __init__(self, d_model: int, residual: bool = False, pixel_colour: bool = False):
        """residual: the position starts where the previous stage left it; pixel_colour: base colour
        view 0's pixel under each Gaussian (the children), else the slot's."""
        super().__init__()
        self.pixel_colour = pixel_colour
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[:3].zero_()
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(
        self, feat: torch.Tensor, box: ObjectBox, frame: SceneFrame, image: torch.Tensor, prev=None
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B*K, G, d), view 0 (B, 3, H, W), prev (see position) -> Gaussians (B, K, G, ...), p."""
        raw = self.mlp(feat)
        mu, p = self.position(raw[..., 0:3], box, prev)
        flat = mu.unflatten(0, (box.shape[0], -1)).flatten(1, 2)  # (B, K*G, 3)
        base = pixel_colours(flat, image, frame).reshape(mu.shape) if self.pixel_colour else box.colour[:, None]
        pixel = frame.pixel_size(flat).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel
        unit = box.extent.mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # G Gaussians tile the box

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + unit * torch.exp(raw[..., 3:6]),
            quat=F.normalize(raw[..., 6:10], dim=-1),
            opacity=torch.sigmoid(raw[..., 10]) * box.presence[:, None],
            rgb=shift_colour(base, raw[..., 11:14]),  # slot (or pixel) colour + a residual
            sh1=raw[..., 14:23].unflatten(-1, (3, 3)),
        )
        return gaussians.map(box.per_scene), p

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, G, 3), them."""
        p = raw if prev is None else prev + raw
        return box.point_at(torch.tanh(p)), p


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
        self, q: torch.Tensor, p: torch.Tensor, gaussians: Gaussians, box: ObjectBox, view: View0
    ) -> torch.Tensor:
        """q (B*K, G, d); where the Gaussians start: p (B*K, G, 3), box coordinates before tanh, and
        the Gaussians (B, K, G, ...) -> q (B*K, G, d)."""
        q = q + self.lifter(q, gaussians, view)
        return self.layer(q, self.pos_embed(position_input(p, gaussians, box)))


def position_input(p: torch.Tensor, gaussians: Gaussians, box: ObjectBox) -> torch.Tensor:
    """Box coordinates before tanh p (B*K, G, 3), the Gaussians (B, K, G, ...) -> [tanh(p), log(scale / box
    half size)] (B*K, G, 6), no gradient: what the position embeddings see."""
    size = (gaussians.scale.flatten(0, 1) / box.extent[:, None]).log()
    return torch.cat([torch.tanh(p), size], -1).detach()


class ChildLayer(nn.Module):
    """q + what each child reads of its own slot in view 0 (PixelLifter) -> cross-attention to the slot's
    parents (positions embedded in queries and keys) -> FFN; pre-norm. Linear in the number of children."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # children's and parents' positions alike
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = mlp(d, FFN_RATIO * d, d, act=nn.GELU)

    def forward(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        gaussians: Gaussians,
        box: ObjectBox,
        view: View0,
        parents_q: torch.Tensor,
        parents_p: torch.Tensor,
        parents: Gaussians,
    ) -> torch.Tensor:
        """Children: q (B*K, M, d), p (B*K, M, 3), where they first read (B, K, M, ...); their parents' q, p
        (B*K, G, ...) and Gaussians (B, K, G, ...) -> the children's q (B*K, M, d)."""
        q = q + self.lifter(q, gaussians, view)
        h, kv = self.norm_q(q), self.norm_kv(parents_q)
        pos = self.pos_embed(position_input(p, gaussians, box))
        pos_parents = self.pos_embed(position_input(parents_p, parents, box))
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
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), ObjectHead(d)
        self.parent_layer, self.parent_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)
        self.child_embed = nn.Parameter(torch.randn(CHILD_DIRECTIONS, d) * 0.1)
        self.register_buffer("dirs", sphere_directions(CHILD_DIRECTIONS), persistent=False)
        self.child_layer = ChildLayer(z_dim, d, image_size)
        self.child_head = ObjectHead(d, residual=True, pixel_colour=True)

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
        [the sketch, the parents, the children (the final ones)]; the boxes; scene frame."""
        side = math.isqrt(attn.shape[-1])
        box = self.region(slots, attn, colours, frame)
        slots = slots.flatten(0, 1)
        view = View0(image=image, features=features, attn=attn.unflatten(2, (side, side)), frame=frame)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, frame, image)
        q = self.parent_layer(q, p, sketch, box, view)
        parents, p_parents = self.parent_head(q, box, frame, image, p)
        q_children, p, at = self.relocate(q, p_parents, parents, box)
        q_children = self.child_layer(q_children, p, at, box, view, q, p_parents, parents)
        children, _ = self.child_head(q_children, box, frame, image, p)
        return [sketch, parents, children], box

    def relocate(
        self, q: torch.Tensor, p: torch.Tensor, parents: Gaussians, box: ObjectBox
    ) -> tuple[torch.Tensor, torch.Tensor, Gaussians]:
        """Parents' q (B*K, G, d), p (B*K, G, 3), Gaussians (B, K, G, ...) -> the children's q, p
        (B*K, M, ...) and where they first read (B, K, M, ...), M = CHILDREN_PER_PARENT x G: shared evenly
        by the live parents, a parent's children together; no gradient through who gets how many."""
        flat = parents.map(lambda v: v.flatten(0, 1))
        n, g = flat.opacity.shape
        m = CHILDREN_PER_PARENT * g
        opacity = flat.opacity.detach() / box.presence[:, None].clamp_min(1e-6)  # before presence
        weight = (opacity > DEAD_OPACITY).to(opacity.dtype)
        weight = torch.where(weight.sum(1, keepdim=True) > 0, weight, torch.ones_like(weight))  # all dead: even
        cdf = (weight / weight.sum(1, keepdim=True)).cumsum(1)  # (B*K, G)
        u = (torch.arange(m, device=cdf.device, dtype=cdf.dtype) + 0.5) / m  # (M,)
        # By counting, not searchsorted (inductor fails to fuse its bucketize into the next LayerNorm):
        # child j's parent = #(cdf < u_j), sorted; a parent's first child = #(u <= the cdf before it).
        parent = (cdf[:, None] < u[:, None]).sum(-1).clamp(max=g - 1)  # (B*K, M)
        first = (u <= F.pad(cdf[:, :-1], (1, 0))[..., None]).sum(-1)  # (B*K, G)
        rank = torch.arange(m, device=cdf.device) - first.gather(1, parent)  # r-th child of its parent

        def take(v: torch.Tensor) -> torch.Tensor:  # (B*K, G, ...) -> (B*K, M, ...)
            return v.gather(1, parent.view(n, m, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:]))

        q = take(q) + self.child_embed[rank % CHILD_DIRECTIONS]
        # r-th child: ceil(r / CHILD_DIRECTIONS) parent sigmas out along direction (r - 1) mod CHILD_DIRECTIONS.
        shell = torch.div(rank + CHILD_DIRECTIONS - 1, CHILD_DIRECTIONS, rounding_mode="floor")
        local = self.dirs[(rank - 1) % CHILD_DIRECTIONS] * shell[..., None]
        scale, quat = take(flat.scale), take(flat.quat)
        offset = quat_rotate(quat, scale * local) / box.half_spans()[:, None]
        # Where the children start, no gradient (as Deformable DETR's reference points between layers):
        # offset before tanh, so a child saturates no more than its parent.
        p = (take(p) + offset).detach()
        at = Gaussians(
            mu=box.point_at(torch.tanh(p)),
            scale=scale / math.sqrt(CHILDREN_PER_PARENT),  # as their scale unit (box / sqrt(N))
            quat=quat,
            opacity=take(flat.opacity),
        )
        return q, p, at.map(box.per_scene)
