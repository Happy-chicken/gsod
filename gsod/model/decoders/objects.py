"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. Gaussians  ObjectHead: G Gaussians inside the box (the sketch), then
                REFINE_BLOCKS refine blocks, each a lifter read, its own decoder layer and
                ObjectHead: the box coordinates before tanh move by a residual.
4. Split      SplitHead: each parent -> SPLIT children, one parent sigma out
                along fixed directions + a residual; colour from view 0's pixels.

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
from gsod.model.lifter import pixel_colours
from gsod.utils.geometry import SceneFrame, camera_directions, pixel_size, quat_rotate

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Refine blocks after the sketch (each its own sampler, layer and head; no shared weights);
# children per parent in the split.
REFINE_BLOCKS = 2
SPLIT = 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, slot tokens, layers; RegionHead MLP width.
N_HEADS, N_TOKENS, N_LAYERS = 4, 8, 2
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

    pixel_colour = False  # base colour: the slot's; SplitHead: view 0's pixel under each Gaussian

    def __init__(self, d_model: int, residual: bool = False):
        """residual: the position starts where the previous block (or the parent) left it."""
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

    def forward(
        self, feat: torch.Tensor, state: dict, frame: SceneFrame, image: torch.Tensor, prev=None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor]:
        """feat (B*K, G, d), view 0 (B, 3, H, W), prev (see position) -> Gaussians (B, K, G, ...), p,
        compactness (presence-weighted mean of log(scale / pixel) - log sigmoid(logit): 0 when
        pixel-sized and opaque)."""
        raw = self.mlp(feat)
        mu, p = self.position(raw[..., 0:3], state, prev)
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*G, 3)
        base = pixel_colours(flat, image, frame).reshape(mu.shape) if self.pixel_colour else state["colour"][:, None]
        pixel = pixel_size(flat, frame).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel
        unit = state["extent"].mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # G Gaussians tile the box
        logit = raw[..., 10]

        gaussians = {
            "mu": mu,
            "scale": pixel + unit * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(logit) * state["presence"][:, None],
            "rgb": shift_colour(base, raw[..., 11:14]),  # slot (or pixel) colour + a residual
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }
        per_slot = ((gaussians["scale"] / pixel).log().mean(-1) - F.logsigmoid(logit)).mean(-1)
        compact = (state["presence"] * per_slot).sum() / state["presence"].sum().clamp_min(1e-6)
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}, p, compact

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


def _sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)


class SplitHead(ObjectHead):
    """Child feature -> one child Gaussian around its parent; colour from view 0's pixel."""

    pixel_colour = True

    def __init__(self, d_model: int):
        super().__init__(d_model, residual=True)
        self.register_buffer("dirs", _sphere_directions(SPLIT), persistent=False)

    def place(self, parent: dict[str, torch.Tensor], local: torch.Tensor) -> torch.Tensor:
        """Parents (..., G, ...), offsets in parent sigmas (..., G*SPLIT, 3) -> child centres:
        one sigma out along the fixed directions + local; child j of parent g at g*SPLIT + j."""
        p = {name: parent[name].repeat_interleave(SPLIT, -2) for name in ("mu", "scale", "quat")}
        local = self.dirs.repeat(parent["mu"].shape[-2], 1) + local
        return p["mu"] + quat_rotate(p["quat"], p["scale"] * local)

    def position(self, raw: torch.Tensor, state: dict, prev: dict[str, torch.Tensor]):
        """prev: the parents (B*K, G, ...) -> child centres (B*K, G*SPLIT, 3), above the floor; None."""
        mu = self.place(prev, raw)
        return torch.cat([mu[..., :2], mu[..., 2:].clamp_min(BACKGROUND_THICKNESS)], -1), None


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
        self.layers = nn.ModuleList(DecoderLayer(d, N_HEADS) for _ in range(N_LAYERS))
        self.region = RegionHead(z_dim)
        self.head = ObjectHead(d)
        # Each refine block its own decoder layer (one: its q already knows its slot and pixels) and head.
        self.refine_layers = nn.ModuleList(DecoderLayer(d, N_HEADS) for _ in range(REFINE_BLOCKS))
        self.refine_heads = nn.ModuleList(ObjectHead(d, residual=True) for _ in range(REFINE_BLOCKS))
        self.child_embed = nn.Parameter(torch.randn(SPLIT, d) * 0.1)
        self.split_head = SplitHead(d)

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
        K = slots.shape[0]
        anchor, extent = self.region(slots, anchor_init, ray)
        state = {
            "k": self.norm_kv(self.to_k(slots).view(K, N_TOKENS, self.d)),  # slot tokens
            "v": self.norm_kv(self.to_v(slots).view(K, N_TOKENS, self.d)),
            "anchor": anchor,
            "extent": extent,
            "colour": colour,
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        q = self.queries.expand(K, -1, -1)
        for layer in self.layers:
            q = layer(q, state["k"], state["v"])
        gaussians, p, _ = self.head(q, state, frame, image)
        return gaussians, box, state, q, p

    def decode(
        self,
        layer: DecoderLayer,
        head: ObjectHead,
        q: torch.Tensor,
        p: torch.Tensor,
        state: dict,
        frame: SceneFrame,
        image: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """One refine block's layer and head: q (B*K, G, d), p (B*K, G, 3) -> Gaussians
        (B, K, G, ...), q, p."""
        q = layer(q, state["k"], state["v"])
        gaussians, p, _ = head(q, state, frame, image, p)
        return gaussians, q, p

    def spawn(self, q: torch.Tensor, parents: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Parents' q (B*K, G, d), Gaussians (B, K, G, ...) -> children's features (B*K, G*SPLIT, d)
        and starting centres (B, K, G*SPLIT, 3), where they read view 0."""
        feat = (q[:, :, None] + self.child_embed).flatten(1, 2)
        return feat, self.split_head.place(parents, torch.zeros_like(parents["mu"]).repeat_interleave(SPLIT, 2))

    def split(
        self, feat: torch.Tensor, parents: dict[str, torch.Tensor], state: dict, frame: SceneFrame, image: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Children's features after their read (B*K, G*SPLIT, d), parents (B, K, G, ...) ->
        children (B, K, G*SPLIT, ...), their compactness."""
        parents = {name: value.flatten(0, 1) for name, value in parents.items()}
        children, _, compact = self.split_head(feat, state, frame, image, parents)
        return children, compact
