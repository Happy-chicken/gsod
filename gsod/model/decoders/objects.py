"""Object decoder: slot -> a box on the floor -> Gaussians in it (scene frame).

box      RegionHead: anchor_init (attention-weighted floor point of view 0's rays) + a shift; half sizes.
sketch   ObjectHead: G Gaussians in the box, tanh(p) of the box coordinates p.
refine   REFINE_ITERS ObjectHeads, each after a lifter read: p += residual.
split    SplitHead: each parent -> SPLIT children, one parent sigma out along fixed directions + residual.
Scale = one view-0 pixel + box mean half size / sqrt(N) x exp(raw); opacity = sigmoid(raw) x presence.
Colour: parents the slot's (gradient to the attention), children view 0's pixel; + a residual.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import mlp, shift_colour
from gsod.model.lifter import pixel_colours, pixel_size
from gsod.utils.geometry import SceneFrame, camera_directions, quat_rotate

# Attention area (fraction of tokens) at which a slot is fully present (fainter below, linearly).
AREA_FULL = 0.006
# Refine rounds after the sketch, each with its own lifter read and head.
REFINE_ITERS = 2
# Split: children per parent.
SPLIT = 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, slot tokens; RegionHead MLP width.
N_HEADS, N_TOKENS = 4, 8
REGION_HIDDEN = 64


# anchor_init weights tokens by attn ** this (lean to the stronger core).
_ANCHOR_SHARPNESS = 2.0


def init_attention_anchor(
    attn: torch.Tensor,
    colours: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """attn (B, K, N), token colours (B, N, 3) -> anchor_init on the floor, its colour (B, K, 3)."""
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
    """attn (B, K, N) -> presence (B*K,): attention area / AREA_FULL, at most 1; detached."""
    return (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0)


def box_corners(anchor: torch.Tensor, extent: torch.Tensor) -> torch.Tensor:
    """Anchor (..., 2), half sizes (..., 3) -> corners (..., 8, 3): 0-3 bottom, 4-7 top."""
    sx = anchor.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
    sy = anchor.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
    top = anchor.new_tensor([0.0] * 4 + [1.0] * 4)
    x = anchor[..., None, 0] + sx * extent[..., None, 0]
    y = anchor[..., None, 1] + sy * extent[..., None, 1]
    z = 2.0 * top * extent[..., None, 2]
    return torch.stack([x, y, z], -1)


class RegionHead(nn.Module):
    """Slot -> box: anchor_init shifted along / across view 0's ray, half sizes (BOX_INIT at first)."""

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


class DecoderLayer(nn.Module):
    """Self-attention among the Gaussians, cross-attention to the slot tokens, FFN; pre-norm."""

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


class ObjectHead(nn.Module):
    """One round: decoder layers, then an MLP -> one Gaussian per feature, in the slot's box."""

    pixel_colour = False  # base colour: the slot's (False) or view 0's pixel under each Gaussian

    def __init__(self, d_model: int, n_layers: int, residual: bool):
        """residual: the position starts where the previous round (or the parent) left it."""
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(d_model, N_HEADS) for _ in range(n_layers))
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
        self, q: torch.Tensor, state: dict, prev=None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """q (B*K, N, d), prev (see position) -> Gaussians (B, K, N, ...), q, p, compactness."""
        for layer in self.layers:
            q = layer(q, state["k"], state["v"])
        raw = self.mlp(q)
        mu, p = self.position(raw[..., 0:3], state, prev)
        gaussians, compact = self.gaussians(raw, mu, state)
        return gaussians, q, p, compact

    def position(self, raw: torch.Tensor, state: dict, prev: torch.Tensor | None):
        """Box coordinates before tanh: raw, or prev + raw (refine) -> centres (B*K, N, 3), them."""
        p = raw if prev is None else prev + raw
        t = torch.tanh(p)
        xy = state["anchor"][:, None] + state["extent"][:, None, :2] * t[..., :2]
        lo, hi = BACKGROUND_THICKNESS, (2.0 * state["extent"][:, 2])[:, None, None]  # above the floor
        return torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1), p

    def gaussians(
        self, raw: torch.Tensor, mu: torch.Tensor, state: dict
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """-> Gaussians (B, K, N, ...) and compactness: presence-weighted mean over slots of
        log(scale / pixel) - log sigmoid(logit) (0: pixel-sized and opaque)."""
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*N, 3)
        if self.pixel_colour:
            base = pixel_colours(flat, state["image"], state["frame"], state["image_size"]).reshape(mu.shape)
        else:
            base = state["colour"][:, None]
        pixel = pixel_size(flat, state["frame"]).reshape(mu.shape[:-1])[..., None]
        unit = state["extent"].mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # N Gaussians tile the box
        scale = pixel + unit * torch.exp(raw[..., 3:6])
        logit, presence = raw[..., 10], state["presence"]
        gaussians = {
            "mu": mu,
            "scale": scale,
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(logit) * presence[:, None],
            "rgb": shift_colour(base, raw[..., 11:14]),
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }
        per_slot = ((scale / pixel).log().mean(-1) - F.logsigmoid(logit)).mean(-1)
        compact = (presence * per_slot).sum() / presence.sum().clamp_min(1e-6)
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}, compact


def _sphere_directions(n: int) -> torch.Tensor:
    """(n, 3) unit vectors spread over the sphere (Fibonacci)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    r = (1.0 - z**2).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * angle.cos(), r * angle.sin(), z], -1)


class SplitHead(ObjectHead):
    """Each parent -> SPLIT children around it, base colour from view 0's pixels."""

    pixel_colour = True

    def __init__(self, d_model: int):
        super().__init__(d_model, 0, residual=True)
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

    def __init__(self, z_dim: int, gaussians_per_slot: int, hidden_dim: int, image_size: tuple[int, int]):
        super().__init__()
        self.image_size = tuple(image_size)
        d = self.d = int(hidden_dim)
        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d) * QUERY_STD)
        self.to_k = nn.Linear(z_dim, N_TOKENS * d)
        self.to_v = nn.Linear(z_dim, N_TOKENS * d)
        self.norm_kv = nn.LayerNorm(d)
        self.region = RegionHead(z_dim)
        # The sketch has two layers: its first self-attention sees only the shared queries.
        self.head = ObjectHead(d, 2, residual=False)
        self.refine_heads = nn.ModuleList(ObjectHead(d, 1, residual=True) for _ in range(REFINE_ITERS))
        self.child_embed = nn.Parameter(torch.randn(SPLIT, d) * 0.1)
        self.split_head = SplitHead(d)

    def forward(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, frame: SceneFrame, image: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
        """Object slots (B, K, C), attention (B, K, N), token colours (B, N, 3), view 0 (B, 3, H, W)
        -> the sketch (B, K, G, ...), the box {anchor_init, anchor, extent}, the state for decode()."""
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
            "presence": presence(attn),
            "shape": (b, n_slots),
            "image": image,
            "image_size": self.image_size,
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
        """q (B*K, G, d) -> Gaussians (B, K, G, ...), q, {"p"}; round_ None: the sketch, else that
        refine round (moves the Gaussians from state["p"])."""
        if round_ is None:
            gaussians, q, p, _ = self.head(q, state)
        else:
            gaussians, q, p, _ = self.refine_heads[round_](q, state, state["p"])
        return gaussians, q, {"p": p}

    def spawn(self, q: torch.Tensor, parents: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Parents' q (B*K, G, d), Gaussians (B, K, G, ...) -> children's features (B*K, G*SPLIT, d)
        and starting centres (B, K, G*SPLIT, 3), where they read view 0."""
        feat = (q[:, :, None] + self.child_embed).flatten(1, 2)
        return feat, self.split_head.place(parents, torch.zeros_like(parents["mu"]).repeat_interleave(SPLIT, 2))

    def split(
        self, feat: torch.Tensor, parents: dict[str, torch.Tensor], state: dict
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Children's features after their read (B*K, G*SPLIT, d), parents (B, K, G, ...) ->
        children (B, K, G*SPLIT, ...), their compactness."""
        parents = {name: value.flatten(0, 1) for name, value in parents.items()}
        children, _, _, compact = self.split_head(feat, state, parents)
        return children, compact
