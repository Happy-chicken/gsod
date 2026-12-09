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
                refine: a RefineLayer (each Gaussian reads view 0's pixels
                around itself, with its slot's ownership as an input, not a gate; then self-attention,
                FFN); the head moves them by a residual on the box coordinates before tanh.
4. Densify    a split score s per refine Gaussian (from its q); DENSE_PARENTS parents drawn by it (Gumbel
                top-k in training, top-k in eval), each split into DENSE_CHILDREN children: q = the
                parent's + its seed's embedding; a DensifyLayer (reads view 0, self-attention among one
                parent's children, FFN); a DensifyHead: within DENSE_REACH of the parent's sigmas, in its
                frame. The final Gaussians: the refine's, parents x (1 - s), and the children x s.

Colour: the slot's colour + a residual from the Gaussian's feature; no pixel copied (view 0's pixels reach
it only through what the feature read).

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale =
one view-0 pixel + box mean half size / sqrt(G) x exp(raw) (G Gaussians tile the box).
Opacity = sigmoid(raw) x presence (attention area / AREA_FULL, at most 1, no gradient):
the attention decides whether a slot shows.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import FLOOR_HALF
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.layers import TransformerLayer, logit, mlp, shift_colour
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.geometry import quat_rotate, sphere_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, the sketch's layers; RegionHead MLP width.
N_HEADS, N_SKETCH_LAYERS = 4, 2
REGION_HIDDEN = 64
# Densify: parents split per slot; children per parent; how far a child may sit from its parent (the parent's
# sigmas); where children start (fraction of that, along spread directions); the split score at first (low:
# the final Gaussians start as the refine's).
DENSE_PARENTS, DENSE_CHILDREN, DENSE_REACH, DENSE_SEED, SPLIT_INIT = 32, 16, 1.5, 0.5, 0.1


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


class ObjectHead(nn.Module):
    """Gaussian feature -> one Gaussian; colour: the slot's + a residual (no pixel copied)."""

    def __init__(self, d_model: int, residual: bool = False, opacity: float = 0.5):
        """residual: the position starts where the previous stage left it; opacity: at first."""
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[:3].zero_()
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)
            out.bias[10] = logit(opacity)

    def forward(
        self, feat: torch.Tensor, box: ObjectBox, frame: SceneFrame, prev=None
    ) -> tuple[Gaussians, torch.Tensor]:
        """feat (B*K, G, d), prev (see position) -> Gaussians (B, K, G, ...), p."""
        raw = self.mlp(feat)
        mu, p = self.position(raw[..., 0:3], box, prev)
        flat = mu.unflatten(0, (box.shape[0], -1)).flatten(1, 2)  # (B, K*G, 3)
        pixel = frame.pixel_size(flat).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel

        gaussians = Gaussians(
            mu=mu,
            scale=pixel + self.unit(box, mu.shape[1], prev) * torch.exp(raw[..., 3:6]),
            quat=F.normalize(raw[..., 6:10], dim=-1),
            opacity=torch.sigmoid(raw[..., 10]) * box.presence[:, None],
            rgb=shift_colour(box.colour[:, None], raw[..., 11:14]),  # the slot's colour + a residual
            sh1=raw[..., 14:23].unflatten(-1, (3, 3)),
        )
        return gaussians.map(box.per_scene), p

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, G, 3), them."""
        p = raw if prev is None else prev + raw
        return box.point_at(torch.tanh(p)), p

    def unit(self, box: ObjectBox, g: int, prev=None) -> torch.Tensor:
        """-> the scale unit (B*K, 1, 1): G Gaussians tile the box."""
        return box.extent.mean(-1)[:, None, None] / math.sqrt(g)


class DensifyHead(ObjectHead):
    """A child's feature -> its Gaussian: in its parent's frame, within DENSE_REACH of its sigmas; its size over
    cbrt(DENSE_CHILDREN) at first."""

    def __init__(self, d_model: int):
        super().__init__(d_model, residual=True)

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: tuple[Gaussians, torch.Tensor]):
        """prev: the parents (B*K, N, ...), the seeds (N, 3) before tanh -> centres (B*K, N, 3), parent frame."""
        parent, seeds = prev
        local = DENSE_REACH * torch.tanh(seeds + raw)
        return parent.mu + quat_rotate(parent.quat, parent.scale * local), local

    def unit(self, box: ObjectBox, g: int, prev=None) -> torch.Tensor:
        """-> the parents' sizes over cbrt(DENSE_CHILDREN) (B*K, N, 3)."""
        return prev[0].scale / DENSE_CHILDREN ** (1 / 3)


def take(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """x (B*K, G, ...), index (B*K, N) -> x at index along dim 1 (B*K, N, ...)."""
    return x.gather(1, index.view(*index.shape, *[1] * (x.dim() - 2)).expand(*index.shape, *x.shape[2:]))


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
    """q + what each Gaussian reads of view 0 (PixelLifter) -> a TransformerLayer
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
        return self.layer(q, self.pos_embed(position_input(torch.tanh(p), gaussians, box)))


def position_input(t: torch.Tensor, gaussians: Gaussians, box: ObjectBox) -> torch.Tensor:
    """Box coordinates t (B*K, G, 3), the Gaussians (B, K, G, ...) -> [t, log(scale / box half size)]
    (B*K, G, 6), no gradient: what the position embeddings see."""
    size = (gaussians.scale.flatten(0, 1) / box.extent[:, None]).log()
    return torch.cat([t.expand_as(size), size], -1).detach()


class DensifyLayer(nn.Module):
    """Children: their parents' q + their seeds' embedding + what each reads of view 0 (PixelLifter) -> a
    TransformerLayer among one parent's children (seeds embedded in queries and keys)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(3, d, d)  # a seed, parent frame
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(self, q: torch.Tensor, local: torch.Tensor, gaussians: Gaussians, view: View0) -> torch.Tensor:
        """Parents' q (B*K, P, d), seeds (M, 3) parent frame, the children there (B, K, P*M, ...) -> the
        children's q (B*K, P*M, d)."""
        pos = self.pos_embed(local)  # (M, d)
        q = (q[:, :, None] + pos).flatten(1, 2)
        q = q + self.lifter(q, gaussians, view)
        families = q.unflatten(1, (-1, DENSE_CHILDREN)).flatten(0, 1)  # (B*K*P, M, d)
        families = self.layer(families, pos.expand_as(families))
        return families.unflatten(0, (q.shape[0], -1)).flatten(1, 2)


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
        self.refine_layer, self.refine_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)
        self.split = mlp(d, d, 1)  # a refine Gaussian's q -> its split score (logit)
        with torch.no_grad():
            self.split[-1].bias.fill_(logit(SPLIT_INIT))
        seeds = math.atanh(DENSE_SEED) * sphere_directions(DENSE_CHILDREN)  # children's seeds, before tanh
        self.register_buffer("seeds", seeds, persistent=False)
        self.densify_layer, self.densify_head = DensifyLayer(z_dim, d, image_size), DensifyHead(d)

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
        [the sketch, the refine, the densified refine (the final ones)]; the boxes; scene frame."""
        side = math.isqrt(attn.shape[-1])
        box = self.region(slots, attn, colours, frame)
        slots = slots.flatten(0, 1)
        view = View0(image=image, features=features, attn=attn.unflatten(2, (side, side)), frame=frame)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, frame)
        q = self.refine_layer(q, p, sketch, box, view)
        refine, _ = self.refine_head(q, box, frame, p)
        return [sketch, refine, self.densify(q, refine, box, frame, view)], box

    def densify(self, q: torch.Tensor, refine: Gaussians, box: ObjectBox, frame: SceneFrame, view: View0) -> Gaussians:
        """Refine q (B*K, G, d), Gaussians (B, K, G, ...) -> the final Gaussians (B, K, G + P*M, ...): the drawn
        parents x (1 - s), their children x s (s their split score)."""
        flat = refine.map(lambda v: v.flatten(0, 1))
        score = self.split(q)[..., 0]  # (B*K, G)
        keys = score.detach()
        if self.training:  # Gumbel top-k: parents drawn by their score, without replacement
            keys = keys - torch.log(-torch.log(torch.rand_like(keys).clamp_min(1e-9)))
        index = keys.topk(DENSE_PARENTS, dim=-1).indices
        s = torch.sigmoid(take(score, index))  # (B*K, P)
        family = index.repeat_interleave(DENSE_CHILDREN, 1)  # each child's parent (B*K, P*M)
        parent = flat.map(lambda v: take(v, family))
        seeds = self.seeds.repeat(DENSE_PARENTS, 1)  # (P*M, 3)
        local = DENSE_REACH * torch.tanh(seeds)
        at = Gaussians(  # where the children read: at their seeds, their size at first
            mu=parent.mu + quat_rotate(parent.quat, parent.scale * local),
            scale=parent.scale / DENSE_CHILDREN ** (1 / 3),
            quat=parent.quat,
            opacity=torch.ones_like(parent.opacity),
        ).map(box.per_scene)
        q_child = self.densify_layer(take(q, index), local[:DENSE_CHILDREN], at, view)
        children, _ = self.densify_head(q_child, box, frame, (parent, seeds))
        children.opacity = children.opacity * box.per_scene(s.repeat_interleave(DENSE_CHILDREN, 1))
        fade = box.per_scene(torch.ones_like(flat.opacity).scatter(1, index, 1 - s))
        return Gaussians.cat([replace(refine, opacity=refine.opacity * fade), children], 2)
