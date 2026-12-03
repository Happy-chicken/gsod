"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. Gaussians  ObjectHead: G Gaussians inside the box (the sketch: decoder layers
                on the slot alone). Then a block: a decoder layer that also
                reads view 0 around each Gaussian, and an ObjectHead; the box
                coordinates before tanh move by a residual.
4. Split      each parent -> SPLIT children, one parent sigma out along fixed
                directions (q: the parent's + a child embedding). The children
                then go through a block of their own; colour from view 0's pixels.

Decoder layers are DiT blocks: the slot conditions every sublayer (adaLN-Zero).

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
from gsod.model.lifter import DeformableAttention, pixel_colours
from gsod.utils.geometry import SceneFrame, camera_directions, pixel_size, quat_rotate, sphere_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Children per parent in the split.
SPLIT = 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, the sketch's layers; RegionHead MLP width.
N_HEADS, N_LAYERS = 4, 2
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


def box_corners(anchor: torch.Tensor, extent: torch.Tensor) -> torch.Tensor:
    """Anchor on the floor (..., 2), half sizes (..., 3) -> 8 corners (..., 8, 3);
    0-3 bottom, 4-7 top, both counter-clockwise."""
    sx = anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
    sy = anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
    top = anchor.new_tensor([0.0] * 4 + [1.0] * 4)
    x = anchor[..., None, 0] + sx * extent[..., None, 0]
    y = anchor[..., None, 1] + sy * extent[..., None, 1]
    z = 2.0 * top * extent[..., None, 2]
    return torch.stack([x, y, z], -1)


class RegionHead(nn.Module):
    """Slot -> the box: anchor = anchor_init + shift along / across view 0's
    ray, half sizes; in units of BOX_INIT, zero at first (a box of half side
    BOX_INIT at anchor_init)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, REGION_HIDDEN, 5)  # shift along, shift across, log (ex, ey, ez)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(
        self, slots: torch.Tensor, anchor_init: torch.Tensor, ray: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """slots (K, C), anchor_init, ray (K, 3) -> anchor on the floor (K, 2), half sizes (K, 3)."""
        raw = self.mlp(slots)
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = BOX_INIT * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        extent = BOX_INIT * torch.exp(raw[:, 2:])
        return anchor, extent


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

        gaussians = {
            "mu": mu,
            "scale": pixel + unit * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]) * state["presence"][:, None],
            "rgb": shift_colour(base, raw[..., 11:14]),  # slot (or pixel) colour + a residual
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}, p

    def position(self, raw: torch.Tensor, state: dict, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, G, 3), them."""
        p = raw if prev is None else prev + raw
        t = torch.tanh(p)  # position in the box, [-1, 1]^3
        xy = state["anchor"][:, None] + state["extent"][:, None, :2] * t[..., :2]
        # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
        lo = BACKGROUND_THICKNESS
        hi = (2.0 * state["extent"][:, 2])[:, None, None]
        mu = torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)
        return mu, p


def box_coordinates(mu: torch.Tensor, state: dict) -> torch.Tensor:
    """Centres (B*K, N, 3) -> their box coordinates before tanh (ObjectHead.position's inverse),
    kept just inside the box."""
    t_xy = (mu[..., :2] - state["anchor"][:, None]) / state["extent"][:, None, :2]
    lo = BACKGROUND_THICKNESS
    hi = (2.0 * state["extent"][:, 2])[:, None, None]
    t_z = 2.0 * (mu[..., 2:] - lo) / (hi - lo) - 1.0
    return torch.atanh(torch.cat([t_xy, t_z], -1).clamp(-1.0 + 1e-4, 1.0 - 1e-4))


class DecoderLayer(nn.Module):
    """A DiT block conditioned on the slot (adaLN-Zero): self-attention among the Gaussians,
    cross-attention to view 0 (if given), FFN. Each sublayer: pre-norm, shifted and scaled by the
    slot; its output gated by the slot (gate 0 at first, so the block starts as the identity).
    With the cross-attention, the self-attention's queries and keys also get an embedding of where
    each Gaussian is (DAB-DETR's positional queries)."""

    def __init__(self, d_model: int, n_heads: int, z_dim: int, cross_attn: DeformableAttention | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cross_attn = cross_attn
        if cross_attn is not None:  # box coordinates (3) and log scale / box half size (3) -> d
            self.pos_embed = mlp(6, d_model, d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)
        self.sublayers = 2 if cross_attn is None else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(z_dim, self.sublayers * 3 * d_model))  # shift, scale, gate
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self, q: torch.Tensor, slot: torch.Tensor, view: dict | None = None, pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """q (K, G, d), slots (K, C); with the cross-attention, view: its inputs besides q, and pos
        (K, G, 6): where each Gaussian is (see decode) -> (K, G, d)."""
        mod = self.modulation(slot)[:, None].chunk(3 * self.sublayers, -1)

        def sublayer(i: int, q: torch.Tensor, f) -> torch.Tensor:
            shift, scale, gate = mod[3 * i : 3 * i + 3]
            return q + gate * f(self.norm(q) * (1 + scale) + shift)

        def self_attention(x: torch.Tensor) -> torch.Tensor:
            qk = x if pos is None else x + self.pos_embed(pos)
            return self.self_attn(qk, qk, x, need_weights=False)[0]

        q = sublayer(0, q, self_attention)
        if self.cross_attn is not None:
            q = sublayer(1, q, lambda x: self.cross_attn(x, **view))
        return sublayer(self.sublayers - 1, q, self.mlp)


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
        self.layers = nn.ModuleList(DecoderLayer(d, N_HEADS, z_dim) for _ in range(N_LAYERS))  # the sketch
        self.region = RegionHead(z_dim)
        self.head = ObjectHead(d)
        # The parents' block and the children's: each its own decoder layer (one, also reading view 0) and head.
        self.refine_layer = DecoderLayer(d, N_HEADS, z_dim, DeformableAttention(z_dim, d, N_HEADS, image_size))
        self.refine_head = ObjectHead(d, residual=True)
        self.child_embed = nn.Parameter(torch.randn(SPLIT, d) * 0.1)
        self.register_buffer("dirs", sphere_directions(SPLIT), persistent=False)
        self.child_layer = DecoderLayer(d, N_HEADS, z_dim, DeformableAttention(z_dim, d, N_HEADS, image_size))
        self.child_head = ObjectHead(d, residual=True, pixel_colour=True)

    def forward(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame, image: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict, torch.Tensor, torch.Tensor]:
        """Object slots (B, K, C), their attention (B, K, N), token colours
        (B, N, 3), view 0's SceneFrames and image -> Gaussians (B, K, G, ...), the box
        {"anchor_init" (B, K, 3), "anchor" (B, K, 2), "extent" (B, K, 3)}, the
        state for decode(), q and p (box coordinates before tanh); scene frame."""
        b, n_slots = slots.shape[:2]
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        anchor, extent = self.region(slots, anchor_init, ray)
        state = {
            "slot": slots,  # the decoder layers' condition
            "anchor": anchor,
            "extent": extent,
            "colour": colour,
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        q = self.queries.expand(slots.shape[0], -1, -1)
        for layer in self.layers:
            q = layer(q, slots)
        gaussians, p = self.head(q, state, frame, image)
        return gaussians, box, state, q, p

    def decode(
        self,
        layer: DecoderLayer,
        head: ObjectHead,
        q: torch.Tensor,
        p: torch.Tensor,
        state: dict,
        view: dict,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """One block's layer and head (the parents' or the children's): q (B*K, G, d), p (B*K, G, 3),
        view: the cross-attention's inputs (DeformableAttention.forward) -> Gaussians (B, K, G, ...), q, p."""
        # Where each Gaussian starts, no gradient (as Deformable DETR's reference points between layers).
        p = p.detach()
        scale = view["gaussians"]["scale"].flatten(0, 1).detach()
        pos = torch.cat([torch.tanh(p), (scale / state["extent"].detach()[:, None]).log()], -1)
        q = layer(q, state["slot"], view, pos)
        gaussians, p = head(q, state, view["frame"], view["image"], p)
        return gaussians, q, p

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
        p = box_coordinates(mu, state)  # where the children start
        at = {
            "mu": self.child_head.position(torch.zeros_like(p), state, p)[0],
            "scale": parent["scale"] / math.sqrt(SPLIT),  # as their scale unit (box / sqrt(N))
            "quat": parent["quat"],
        }
        return q, p, {name: value.unflatten(0, state["shape"]) for name, value in at.items()}
