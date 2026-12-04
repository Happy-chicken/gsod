"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez); a yaw
                about +z (relative to the ray). The box spans, in its own
                frame (turned by the yaw), x, y: anchor +- (ex, ey), z: [0,
                2 ez], so its centre is at height ez. The Gaussians' positions,
                orientations and SH are predicted in that frame (the object's
                own: shared queries can learn what is where on an object).
3. Stages     a layer and an ObjectHead -> Gaussians inside the box. The
                sketch: G of them from the slot alone (a SketchLayer: learned
                queries modulated by the slot, then self-attention, FFN). The
                parents: a
                RefineLayer (each Gaussian reads its own slot's pixels in view 0
                around itself, then self-attention, FFN); the head moves them by
                a residual on the box coordinates before tanh.
4. Split      each parent -> SPLIT children, one parent sigma out along fixed
                directions (q: the parent's + a child embedding); then the
                children's stage, the same way; colour from view 0's pixels.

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

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import mlp, shift_colour
from gsod.model.decoders.lifter import PixelLifter, pixel_colours
from gsod.utils.geometry import (
    SceneFrame,
    camera_directions,
    pixel_size,
    quat_mul,
    quat_rotate,
    rotate_sh1,
    sphere_directions,
    yaw_matrix,
    yaw_quat,
)

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Children per parent in the split.
SPLIT = 4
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
    # Pixel centre of each token (a side x side grid over the image).
    h, w = image_size
    side = int(round(attn.shape[-1] ** 0.5))
    idx = torch.arange(side, device=frame.rot.device, dtype=frame.rot.dtype)
    u = (idx + 0.5) * w / side - 0.5
    v = (idx + 0.5) * h / side - 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    # Back-project with the camera: each token's view-0 ray (B, N, 3).
    rays = camera_directions(torch.stack([uu, vv], -1).reshape(-1, 2), frame.intrinsics) @ frame.rot.mT
    # Where each ray meets the floor z = 0 (rays not going down stay at the camera), kept on the floor.
    t = (-frame.origin[..., 2:] / rays[..., 2].clamp(max=-1e-6)).clamp(min=0.0)
    xy = (frame.origin[..., None, :2] + t[..., None] * rays[..., :2]).clamp(-FLOOR_HALF, FLOOR_HALF)
    points = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1)
    # Attention-weighted mean, weights attn ** _ANCHOR_SHARPNESS normalised.
    p = (_ANCHOR_SHARPNESS * attn.clamp_min(1e-8).log()).softmax(dim=-1)
    return p @ points, p @ colours


def box_corners(anchor: torch.Tensor, extent: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Anchor on the floor (..., 2), half sizes (..., 3), yaw (...) -> 8 corners (..., 8, 3);
    0-3 bottom, 4-7 top, both counter-clockwise."""
    sx = anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
    sy = anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
    top = anchor.new_tensor([0.0] * 4 + [1.0] * 4)
    dx, dy = sx * extent[..., None, 0], sy * extent[..., None, 1]  # in the box's frame
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    x = anchor[..., None, 0] + c * dx - s * dy
    y = anchor[..., None, 1] + s * dx + c * dy
    z = 2.0 * top * extent[..., None, 2]
    return torch.stack([x, y, z], -1)


class RegionHead(nn.Module):
    """Slot -> the box: anchor = anchor_init + shift along / across view 0's
    ray, half sizes; in units of BOX_INIT, zero at first (a box of half side
    BOX_INIT at anchor_init); yaw = the ray's + an angle (a (cos, sin) pair: no jump at +-pi), 0 at
    first (the box faces along the ray)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, REGION_HIDDEN, 7)  # shift along, shift across, log (ex, ey, ez), yaw (cos, sin)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()
            self.mlp[-1].bias[5] = 1.0  # yaw: 0 relative to the ray

    def forward(
        self, slots: torch.Tensor, anchor_init: torch.Tensor, ray: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """slots (K, C), anchor_init, ray (K, 3) -> anchor on the floor (K, 2), half sizes (K, 3),
        yaw (K,)."""
        raw = self.mlp(slots)
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = BOX_INIT * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        extent = BOX_INIT * torch.exp(raw[:, 2:5])
        yaw = torch.atan2(along[:, 1], along[:, 0]) + torch.atan2(raw[:, 6], raw[:, 5])
        return anchor, extent, yaw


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
        self, feat: torch.Tensor, state: dict, frame: SceneFrame, image: torch.Tensor, prev=None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """feat (B*K, G, d), view 0 (B, 3, H, W), prev (see position) -> Gaussians (B, K, G, ...), p."""
        raw = self.mlp(feat)
        mu, p = self.position(raw[..., 0:3], state, prev)
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*G, 3)
        base = pixel_colours(flat, image, frame).reshape(mu.shape) if self.pixel_colour else state["colour"][:, None]
        pixel = pixel_size(flat, frame).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel
        unit = state["extent"].mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # G Gaussians tile the box
        quat = F.normalize(raw[..., 6:10], dim=-1)  # in the box's frame

        gaussians = {
            "mu": mu,
            "scale": pixel + unit * torch.exp(raw[..., 3:6]),
            # Orientation and SH predicted in the box's frame, turned by its yaw.
            "quat": quat_mul(yaw_quat(state["yaw"])[:, None].expand_as(quat), quat),
            "opacity": torch.sigmoid(raw[..., 10]) * state["presence"][:, None],
            "rgb": shift_colour(base, raw[..., 11:14]),  # slot (or pixel) colour + a residual
            "sh1": rotate_sh1(raw[..., 14:23].unflatten(-1, (3, 3)), yaw_matrix(state["yaw"])),
        }
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}, p

    def position(self, raw: torch.Tensor, state: dict, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, G, 3), them."""
        p = raw if prev is None else prev + raw
        t = torch.tanh(p)  # position in the box, [-1, 1]^3, its own frame
        local = state["extent"][:, None, :2] * t[..., :2]
        xy = state["anchor"][:, None] + local @ box_rotation(state).mT
        # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
        lo = BACKGROUND_THICKNESS
        hi = (2.0 * state["extent"][:, 2])[:, None, None]
        mu = torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)
        return mu, p


def box_rotation(state: dict) -> torch.Tensor:
    """The boxes' yaw -> its rotation of the floor (B*K, 2, 2): the box's frame -> the scene's."""
    return yaw_matrix(state["yaw"])[..., :2, :2]


def box_coordinates(mu: torch.Tensor, state: dict) -> torch.Tensor:
    """Centres (B*K, N, 3) -> their box coordinates before tanh (ObjectHead.position's inverse),
    kept just inside the box."""
    t_xy = ((mu[..., :2] - state["anchor"][:, None]) @ box_rotation(state)) / state["extent"][:, None, :2]
    lo = BACKGROUND_THICKNESS
    hi = (2.0 * state["extent"][:, 2])[:, None, None]
    t_z = 2.0 * (mu[..., 2:] - lo) / (hi - lo) - 1.0
    return torch.atanh(torch.cat([t_xy, t_z], -1).clamp(-1.0 + 1e-4, 1.0 - 1e-4))


class TransformerLayer(nn.Module):
    """Self-attention among a slot's Gaussians (pos, if given, added to its queries and keys:
    DAB-DETR's positional queries), FFN; pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """x (K, G, d), pos (K, G, d) -> (K, G, d)."""
        h = self.norm_self(x)
        qk = h if pos is None else h + pos
        x = x + self.self_attn(qk, qk, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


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
        self, q: torch.Tensor, p: torch.Tensor, gaussians: dict[str, torch.Tensor], state: dict, view: dict
    ) -> torch.Tensor:
        """q (B*K, G, d); where the Gaussians start: p (B*K, G, 3), box coordinates before tanh, and
        their "mu", "scale", "quat" (B, K, G, ...); view 0's {"image", "features", "attn", "frame"}
        -> q (B*K, G, d)."""
        q = q + self.lifter(q, gaussians, **view)
        size = (gaussians["scale"].flatten(0, 1) / state["extent"][:, None]).log()
        return self.layer(q, self.pos_embed(torch.cat([torch.tanh(p), size], -1).detach()))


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
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d) * QUERY_STD)
        self.region = RegionHead(z_dim)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), ObjectHead(d)
        self.parent_layer, self.parent_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)
        self.child_embed = nn.Parameter(torch.randn(SPLIT, d) * 0.1)
        self.register_buffer("dirs", sphere_directions(SPLIT), persistent=False)
        self.child_layer = RefineLayer(z_dim, d, image_size)
        self.child_head = ObjectHead(d, residual=True, pixel_colour=True)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        """Object slots (B, K, C), their attention (B, K, N), token colours (B, N, 3), view 0's
        SceneFrames, image and pixel features (B, C', H, W) -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the parents, the children (the final ones)]; the box {"anchor_init" (B, K, 3),
        "anchor" (B, K, 2), "extent" (B, K, 3), "yaw" (B, K), "presence" (B, K)}; scene frame."""
        b, n_slots = slots.shape[:2]
        side = math.isqrt(attn.shape[-1])
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        anchor, extent, yaw = self.region(slots, anchor_init, ray)
        state = {
            "anchor": anchor,
            "extent": extent,
            "yaw": yaw,
            "colour": colour,
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        box["yaw"] = yaw.unflatten(0, (b, n_slots))
        box["presence"] = state["presence"].unflatten(0, (b, n_slots))
        view = {"image": image, "features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, state, frame, image)
        q = self.parent_layer(q, p, sketch, state, view)
        parents, p = self.parent_head(q, state, frame, image, p)
        q, p, at = self.split(q, parents, state)
        q = self.child_layer(q, p, at, state, view)
        children, _ = self.child_head(q, state, frame, image, p)
        return [sketch, parents, children], box

    def split(
        self, q: torch.Tensor, parents: dict[str, torch.Tensor], state: dict
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Parents' q (B*K, G, d), Gaussians (B, K, G, ...) -> the children's q, p (B*K, G*SPLIT, ...)
        and where they first read {"mu", "scale", "quat"} (B, K, G*SPLIT, ...): one parent sigma out
        along the fixed directions; child j of parent g at g*SPLIT + j."""
        q = (q[:, :, None] + self.child_embed).flatten(1, 2)
        parent = {name: parents[name].flatten(0, 1).repeat_interleave(SPLIT, 1) for name in ("mu", "scale", "quat")}
        local = self.dirs.repeat(parents["mu"].shape[2], 1)
        mu = parent["mu"] + quat_rotate(parent["quat"], parent["scale"] * local)
        # Where the children start, no gradient (as Deformable DETR's reference points between layers).
        p = box_coordinates(mu, state).detach()
        at = {
            "mu": self.child_head.position(torch.zeros_like(p), state, p)[0],
            "scale": parent["scale"] / math.sqrt(SPLIT),  # as their scale unit (box / sqrt(N))
            "quat": parent["quat"],
        }
        return q, p, {name: value.unflatten(0, state["shape"]) for name, value in at.items()}
