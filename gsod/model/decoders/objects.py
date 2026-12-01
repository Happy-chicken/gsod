"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. Gaussians  ObjectHead: G Gaussians inside the box (the sketch). Then
                REFINE_ITERS refine rounds, each with its own decoder layers
                and head (DETR3D / GaussianFormer style): a round moves the
                Gaussians by a residual in the box's pre-tanh coordinates.
4. Split      SplitHead: each of the G parents -> SPLIT children (a
                feed-forward 3DGS split): child features = parent q + a
                learned child embedding, a pixel read (the lifter), then an
                MLP; children sit within the parent's ellipsoid, SPLIT_SHRINK
                times smaller. G * SPLIT Gaussians per slot in the end. Colour: view
                0's pixel under each child + a residual (sharp detail).
                Colour: the slot's colour (attention-weighted mean of view 0,
                so the render's colour error reaches the attention: the
                grouping signal) shifted by a learned residual.

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale = one view-0
pixel at its depth + a free part (unbounded above): nothing shrinks below a pixel. A refine round
scales the previous round's free part; a child, its parent's.
Opacity = per-slot share of its brightest Gaussian x presence: a smoothstep of the
slot's attention area from AREA_EMPTY (0: the slot draws nothing) to AREA_FULL (1),
no gradient (a gate, not a push on the attention): the attention decides whether a slot shows.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import mlp, shift_colour
from gsod.model.lifter import pixel_colours, pixel_size
from gsod.utils.geometry import SceneFrame, camera_directions, quat_mul, quat_rotate

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# At or below this area a slot is absent (presence 0); smoothstep in between.
AREA_EMPTY = 0.002
# Refine rounds after the sketch (lifter read + own decoder layers and head each).
REFINE_ITERS = 2
# Split: children per parent; child scale = parent scale / SPLIT_SHRINK (3DGS: 1.6); children start
# CHILD_SPREAD parent sigmas out (fixed directions) and move at most SPLIT_RANGE sigmas from there.
SPLIT = 4
SPLIT_SHRINK = 1.6
CHILD_SPREAD = 0.5
SPLIT_RANGE = 2.0
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Initial Gaussian scale, as a fraction of the initial box (not the current one).
SCALE_FRACTION = 0.1
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, slot tokens, layers; RegionHead MLP width.
N_HEADS, N_TOKENS, N_LAYERS = 4, 8, 2
# Decoder layers per refine round (the sketch has N_LAYERS: its first self-attention sees only
# the shared queries; a refine round's q already knows its slot and pixels).
REFINE_LAYERS = 1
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


def presence(attn: torch.Tensor) -> torch.Tensor:
    """Object slots' attention (B, K, N) -> presence (B*K,): smoothstep of the attention area (mean
    over tokens) from AREA_EMPTY to AREA_FULL; detached."""
    area = attn.detach().mean(-1).flatten()
    x = ((area - AREA_EMPTY) / (AREA_FULL - AREA_EMPTY)).clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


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
    """Gaussian feature -> one Gaussian (its colour as a residual on a base colour)."""

    def __init__(self, d_model: int, residual: bool = False):
        """residual: a refine round's head; its position residual starts at zero."""
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[:3].zero_()  # Gaussians start where the previous round left them
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(
        self,
        feat: torch.Tensor,
        anchor: torch.Tensor,
        extent: torch.Tensor,
        prev: torch.Tensor | None = None,
        prev_scale: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """feat (K, G, d), box anchor (K, 2), half sizes (K, 3), the previous round's box
        coordinates before tanh and free scale (K, G, 3; None: absolute) -> Gaussians (K, G, ...)
        with "rgb_shift" (logit residual on the base colour) instead of "rgb" and "scale_free"
        (above a pixel) instead of "scale", these coordinates."""
        raw = self.mlp(feat)
        p = raw[..., 0:3] if prev is None else prev + raw[..., 0:3]
        t = torch.tanh(p)  # position in the box, [-1, 1]^3
        xy = anchor[:, None] + extent[:, None, :2] * t[..., :2]
        # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
        lo = BACKGROUND_THICKNESS
        hi = (2.0 * extent[:, 2])[:, None, None]
        mu = torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)

        return {
            "mu": mu,
            "scale_free": (SCALE_FRACTION * BOX_INIT if prev_scale is None else prev_scale) * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]),
            "rgb_shift": raw[..., 11:14],
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }, p


def _sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)


class SplitHead(nn.Module):
    """Child feature -> one child Gaussian, relative to its parent (scene frame)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight[:3].zero_()  # children start at their fixed directions
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # the parent's orientation
        self.register_buffer("dirs", _sphere_directions(SPLIT), persistent=False)

    def place(self, parent: dict[str, torch.Tensor], local: torch.Tensor) -> torch.Tensor:
        """Parent Gaussians (..., G, ...), child offsets in parent sigmas (..., G*SPLIT, 3) ->
        child centres (..., G*SPLIT, 3): CHILD_SPREAD sigmas out along the fixed directions + local."""
        p = {name: parent[name].repeat_interleave(SPLIT, -2) for name in ("mu", "scale", "quat")}
        local = CHILD_SPREAD * self.dirs.repeat(parent["mu"].shape[-2], 1) + local
        return p["mu"] + quat_rotate(p["quat"], p["scale"] * local)

    def forward(self, feat: torch.Tensor, parent: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Child features (K, G*SPLIT, d), parent Gaussians (K, G, ...) with "share" (their opacity
        before presence) -> children (K, G*SPLIT, ...), "rgb_shift" instead of "rgb"; parent g's
        children are g*SPLIT ... . A child's opacity starts at its parent's share."""
        raw = self.mlp(feat)
        p = {name: parent[name].repeat_interleave(SPLIT, 1) for name in ("scale_free", "quat", "share")}
        mu = self.place(parent, SPLIT_RANGE * torch.tanh(raw[..., 0:3]))
        mu = torch.cat([mu[..., :2], mu[..., 2:].clamp_min(BACKGROUND_THICKNESS)], -1)  # above the floor
        return {
            "mu": mu,
            "scale_free": p["scale_free"] / SPLIT_SHRINK * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(quat_mul(p["quat"], F.normalize(raw[..., 6:10], dim=-1)), dim=-1),
            "opacity": torch.sigmoid(torch.logit(p["share"].clamp(1e-4, 1 - 1e-4)) + raw[..., 10]),
            "rgb_shift": raw[..., 11:14],
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }


class DecoderLayer(nn.Module):
    """Self-attention among the Gaussians, cross-attention to the slot tokens,
    FFN; pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q (K, G, d), slot tokens k, v (K, M, d) -> (K, G, d)."""
        x = self.norm_self(q)
        q = q + self.self_attn(x, x, x, need_weights=False)[0]
        q = q + self.cross_attn(self.norm_cross(q), k, v, need_weights=False)[0]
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
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d) * QUERY_STD)
        self.to_k = nn.Linear(z_dim, N_TOKENS * d)
        self.to_v = nn.Linear(z_dim, N_TOKENS * d)
        self.norm_kv = nn.LayerNorm(d)
        self.layers = nn.ModuleList(DecoderLayer(d, N_HEADS) for _ in range(N_LAYERS))  # the sketch
        self.region = RegionHead(z_dim)
        self.head = ObjectHead(d)
        # Each refine round: its own layers and head.
        self.refine_layers = nn.ModuleList(
            nn.ModuleList(DecoderLayer(d, N_HEADS) for _ in range(REFINE_LAYERS)) for _ in range(REFINE_ITERS)
        )
        self.refine_heads = nn.ModuleList(ObjectHead(d, residual=True) for _ in range(REFINE_ITERS))
        # Split: a child embedding per child (small: children differ by where they start), its head.
        self.child_embed = nn.Parameter(torch.randn(SPLIT, d) * 0.1)
        self.split_head = SplitHead(d)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        image: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
        """Object slots (B, K, C), their attention (B, K, N), token colours
        (B, N, 3), view 0's SceneFrames and image (B, 3, H, W) -> Gaussians (B, K, G, ...), the box
        {"anchor_init" (B, K, 3), "anchor" (B, K, 2), "extent" (B, K, 3)} and the
        state for decode(); scene frame."""
        b, n_slots = slots.shape[:2]
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        K = slots.shape[0]
        anchor, extent = self.region(slots, anchor_init, ray)
        state = {
            "k": self.norm_kv(self.to_k(slots).view(K, N_TOKENS, self.d)),  # slot tokens
            "v": self.norm_kv(self.to_v(slots).view(K, N_TOKENS, self.d)),
            "anchor": anchor,
            "extent": extent,
            "colour": colour,  # (B*K, 3) the slot's, from its attention (gradient to it)
            "presence": presence(attn),
            "shape": (b, n_slots),
            "image": image,
            "frame": frame,
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        gaussians, state["q"], carry = self.decode(self.queries.expand(K, -1, -1), state)
        state.update(carry)
        state["mu"] = gaussians["mu"]  # where the lifter samples
        return gaussians, box, state

    def decode(
        self, q: torch.Tensor, state: dict, round_: int | None = None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """q (B*K, G, d) through the decoder layers (cross-attention to the slot tokens) ->
        Gaussians (B, K, G, ...) in the box, q after the layers, what the next round starts from
        {"p": box coordinates before tanh, "s": free scale} (B*K, G, 3). round_: None for the
        sketch (Gaussians placed anew); refine round round_ uses its own layers and head and moves
        and rescales the Gaussians from state["p"], state["s"]."""
        if round_ is None:
            layers, head, prev, prev_scale = self.layers, self.head, None, None
        else:
            layers, head = self.refine_layers[round_], self.refine_heads[round_]
            prev, prev_scale = state["p"], state["s"]
        for layer in layers:
            q = layer(q, state["k"], state["v"])
        gaussians, p = head(q, state["anchor"], state["extent"], prev, prev_scale)
        gaussians, free = self._finish(gaussians, state)
        return gaussians, q, {"p": p, "s": free}

    def spawn(self, q: torch.Tensor, parents: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Parents' q (B*K, G, d) and Gaussians (B, K, G, ...) -> the children's features
        (B*K, G*SPLIT, d) and their starting centres, where they read view 0 (B, K, G*SPLIT, 3)."""
        feat = (q[:, :, None] + self.child_embed).flatten(1, 2)
        return feat, self.split_head.place(parents, torch.zeros_like(parents["mu"]).repeat_interleave(SPLIT, 2))

    def split(
        self, feat: torch.Tensor, parents: dict[str, torch.Tensor], state: dict
    ) -> dict[str, torch.Tensor]:
        """Children's features after their pixel read (B*K, G*SPLIT, d), parent Gaussians
        (B, K, G, ...) -> the children (B, K, G*SPLIT, ...), scene frame."""
        parents = {name: value.flatten(0, 1) for name, value in parents.items()}
        # The parents' opacity before presence (_finish applies presence once, to the children).
        parents["share"] = parents["opacity"] / state["presence"][:, None].clamp_min(1e-6)
        parents["scale_free"] = state["s"]
        children = self.split_head(feat, parents)
        return self._finish(children, state, pixel_colour=True)[0]

    def _finish(
        self, gaussians: dict[str, torch.Tensor], state: dict, pixel_colour: bool = False
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Gaussians (B*K, N, ...) with "rgb_shift", "scale_free" -> (B, K, N, ...) and the free
        scale (B*K, N, 3): colour = the slot's colour (parents) or view 0's pixel under each Gaussian
        (pixel_colour: children) + the residual; scale = one view-0 pixel at its depth + the free
        part; opacity = share of the slot's brightest x presence."""
        mu = gaussians["mu"].unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*N, 3)
        if pixel_colour:
            base = pixel_colours(mu, state["image"], state["frame"], self.image_size).reshape(gaussians["mu"].shape)
        else:
            base = state["colour"][:, None]
        gaussians["rgb"] = shift_colour(base, gaussians.pop("rgb_shift"))
        free = gaussians.pop("scale_free")
        gaussians["scale"] = pixel_size(mu, state["frame"]).reshape(free.shape[:-1])[..., None] + free
        opacity = gaussians["opacity"]
        gaussians["opacity"] = opacity / opacity.amax(dim=1, keepdim=True).clamp_min(1e-6) * state["presence"][:, None]
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}, free
