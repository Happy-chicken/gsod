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
4. Fill       FILL_N new Gaussians where the refine is missing: of a FILL_SIDE^3 grid of candidates
                in the box, FILL_N at random among those the refine does not cover (coverage below
                COVERED), no gradient. q from the point (position, depth against its slot's refine
                surface in view 0) and the slot; a FillLayer (reads view 0, cross-attends to the
                slot's refine Gaussians, FFN); a FillHead: within FILL_JITTER spacings of the point,
                faint at first. The final Gaussians: the refine's and the fill's together.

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

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import FLOOR_HALF
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.layers import FFN_RATIO, TransformerLayer, logit, mlp, positional_encoding, shift_colour
from gsod.structures import Gaussians, ObjectBox, SceneFrame, View0
from gsod.utils.geometry import quat_rotate
from gsod.utils.splatter import splat

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, the sketch's layers; RegionHead MLP width.
N_HEADS, N_SKETCH_LAYERS = 4, 2
REGION_HIDDEN = 64
# Fill: candidates per box side; new Gaussians per slot; how far one may move (candidate spacings); its
# opacity at first; frequency bands of its position encoding; near plane of the refine surface render.
FILL_SIDE, FILL_N, FILL_JITTER, FILL_OPACITY, FILL_PE_BANDS = 12, 128, 1.0, 0.05, 4
SURFACE_NEAR = 1e-3
# Refine coverage at which a candidate counts as taken; eval's fixed candidate order: index x this, mod 1.
COVERED, GOLDEN = 0.9, (math.sqrt(5.0) - 1.0) / 2.0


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
            scale=pixel + self.unit(box, mu.shape[1]) * torch.exp(raw[..., 3:6]),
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

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> the scale unit (B*K, 1, 1): G Gaussians tile the box."""
        return box.extent.mean(-1)[:, None, None] / math.sqrt(g)


class FillHead(ObjectHead):
    """A fill feature -> its Gaussian: within FILL_JITTER candidate spacings of its point, about a spacing wide
    and faint (FILL_OPACITY) at first."""

    def __init__(self, d_model: int):
        super().__init__(d_model, residual=True, opacity=FILL_OPACITY)

    def position(self, raw: torch.Tensor, box: ObjectBox, prev: torch.Tensor):
        """prev: the points (B*K, N, 3), box coordinates -> centres (B*K, N, 3), box coordinates."""
        t = prev + FILL_JITTER * 2 / FILL_SIDE * torch.tanh(raw)
        return box.point_at(t), t

    def unit(self, box: ObjectBox, g: int) -> torch.Tensor:
        """-> half a candidate spacing along each axis (B*K, 1, 3)."""
        return box.half_spans()[:, None] / FILL_SIDE


def box_grid(side: int) -> torch.Tensor:
    """-> the centres of side^3 cells tiling [-1, 1]^3 (side^3, 3), box coordinates."""
    c = (torch.arange(side) + 0.5) / side * 2 - 1
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).flatten(0, 2)


def coverage(points: torch.Tensor, gaussians: Gaussians, presence: torch.Tensor) -> torch.Tensor:
    """Points (B*K, M, 3), each slot's Gaussians (B*K, G, ...), presence (B*K) -> how much they cover each
    point (B*K, M): 1 - prod(1 - opacity x density), opacity before presence."""
    diff = points[:, :, None] - gaussians.mu[:, None]  # (B*K, M, G, 3)
    inverse = (gaussians.quat * gaussians.quat.new_tensor([1.0, -1.0, -1.0, -1.0]))[:, None].expand(*diff.shape[:3], 4)
    local = quat_rotate(inverse, diff) / gaussians.scale[:, None]
    alpha = (gaussians.opacity / presence[:, None].clamp_min(1e-6)).clamp(max=1 - 1e-4)
    density = torch.exp(-0.5 * local.square().sum(-1))
    return 1 - torch.log1p(-alpha[:, None] * density).sum(-1).exp()


def view0_sample(maps: torch.Tensor, points: torch.Tensor, frame: SceneFrame, image_size) -> torch.Tensor:
    """Per-slot maps over view 0 (B*K, C, h, w), scene-frame points (B, K, N, 3) -> the maps at their view-0
    pixels (B*K, N, C), bilinear; 0 outside the image."""
    b, k, n = points.shape[:3]
    h, w = image_size
    uv = frame.pixels(points.flatten(1, 2)).reshape(b * k, n, 2)
    grid = ((uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1)[:, :, None]
    return F.grid_sample(maps, grid, align_corners=False)[..., 0].transpose(1, 2)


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


class FillLayer(nn.Module):
    """q + what each fill point reads of view 0 (PixelLifter) -> cross-attention to the slot's refine Gaussians
    (positions embedded in queries and keys) -> FFN; pre-norm."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # fill points' and refine Gaussians' positions alike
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
        refine_q: torch.Tensor,
        refine_t: torch.Tensor,
        refine: Gaussians,
    ) -> torch.Tensor:
        """Fill points: q (B*K, N, d), t (B*K, N, 3) box coordinates, Gaussians there (B, K, N, ...); the refine's
        q (B*K, G, d), t (B*K, G, 3), Gaussians (B, K, G, ...) -> the fill points' q (B*K, N, d)."""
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
        self.refine_layer, self.refine_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)
        self.image_size = tuple(image_size)
        self.register_buffer("candidates", box_grid(FILL_SIDE), persistent=False)
        # A fill point's [position encoding, refine alpha and depth against it there] -> its q, with the slot's.
        self.fill_query = mlp(3 + 6 * FILL_PE_BANDS + 2, d, d)
        self.fill_slot = nn.Linear(z_dim, d)
        self.fill_layer, self.fill_head = FillLayer(z_dim, d, image_size), FillHead(d)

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
        [the sketch, the refine, the refine's and the fill's together (the final ones)]; the boxes; scene frame."""
        side = math.isqrt(attn.shape[-1])
        box = self.region(slots, attn, colours, frame)
        slots = slots.flatten(0, 1)
        view = View0(image=image, features=features, attn=attn.unflatten(2, (side, side)), frame=frame)

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, box, frame)
        q = self.refine_layer(q, p, sketch, box, view)
        refine, p = self.refine_head(q, box, frame, p)

        t = self.choose_fill(refine, box)
        at = self.fill_points(t, box)
        alpha, depth = view0_sample(self.surface_maps(refine, frame), at.mu, frame, self.image_size).unbind(-1)
        z = frame.to_camera(at.mu.flatten(1, 2))[..., 2].reshape(alpha.shape)
        behind = (alpha * z - depth) / box.extent.mean(-1)[:, None]  # alpha x (its depth - the surface's), box units
        point = torch.cat([positional_encoding(t, FILL_PE_BANDS), alpha[..., None], behind[..., None]], -1)
        q_fill = self.fill_query(point) + self.fill_slot(slots)[:, None]
        q_fill = self.fill_layer(q_fill, t, at, box, view, q, torch.tanh(p), refine)
        fill, _ = self.fill_head(q_fill, box, frame, t)
        return [sketch, refine, Gaussians.cat([refine, fill], 2)], box

    def choose_fill(self, refine: Gaussians, box: ObjectBox) -> torch.Tensor:
        """Refine Gaussians (B, K, G, ...) -> box coordinates (B*K, FILL_N, 3) of FILL_N candidates the refine
        does not cover, at random in training, in a fixed spread-out order in eval (covered ones only if
        too few are free); no gradient."""
        with torch.no_grad():
            t = self.candidates.expand(box.extent.shape[0], -1, -1)
            covered = coverage(box.point_at(t), refine.map(lambda v: v.flatten(0, 1)), box.presence) >= COVERED
            if self.training:
                keys = torch.rand(covered.shape, device=t.device)
            else:
                keys = (torch.arange(t.shape[1], device=t.device) * GOLDEN).frac().expand(covered.shape)
            index = (keys - covered.to(keys.dtype)).topk(FILL_N, dim=-1).indices  # free ones first
            return t.gather(1, index[..., None].expand(-1, -1, 3))

    def fill_points(self, t: torch.Tensor, box: ObjectBox) -> Gaussians:
        """Box coordinates (B*K, N, 3) -> a Gaussian at each (B, K, N, ...), half a spacing wide: where they read."""
        return Gaussians(
            mu=box.point_at(t),
            scale=(box.half_spans()[:, None] / FILL_SIDE).expand_as(t),
            quat=t.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(*t.shape[:2], 4),
            opacity=t.new_ones(t.shape[:2]),
        ).map(box.per_scene)

    @torch.compiler.disable
    def surface_maps(self, refine: Gaussians, frame: SceneFrame) -> torch.Tensor:
        """Refine Gaussians (B, K, G, ...) -> each slot's in view 0 (B*K, 2, H, W): [alpha, alpha x camera
        depth]; no gradient."""
        g = refine.detach()
        b, k, n = g.mu.shape[:3]
        z = frame.to_camera(g.mu.flatten(1, 2))[..., 2:].reshape(b * k, n, 1)
        cam2scene = torch.zeros(b, 4, 4, device=z.device, dtype=z.dtype)
        cam2scene[:, :3, :3], cam2scene[:, :3, 3], cam2scene[:, 3, 3] = frame.rot, frame.origin, 1.0
        cams = cam2scene.repeat_interleave(k, 0)[:, None]  # (B*K, 1, 4, 4)
        ks = frame.intrinsics.repeat_interleave(k, 0)[:, None]
        out = splat(g.map(lambda v: v.flatten(0, 1)), cams, self.image_size, ks, SURFACE_NEAR, features=z)
        return torch.cat([out["alpha"][:, 0], out["features"][:, 0]], 1)
