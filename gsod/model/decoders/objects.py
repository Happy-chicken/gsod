"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it,
decoded twice: a sketch, then a refinement from what the sketch sees in view 0.

1. anchor_init  each view-0 token lifted with the aligned depth map (pretrained
                monocular depth, encoders/depth.py) and dropped onto the floor
                z = 0; their attention-weighted mean = anchor_init, the starting
                point on the floor (the footprint of what the slot sees, not
                where its rays meet the floor behind it).
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. sketch       G learned queries through the decoder layers (cross-attention
                to the slot's tokens, self-attention, FFN; each modulated by
                the slot vector, adaLN-Zero) -> ObjectHead: G Gaussians in the box.
4. lift         PixelLifter (lifter.py): each sketch Gaussian reads view 0
                around its pixel, with its depth relative to the depth map
                -> its q is updated.
5. refine       the updated q through the same layers and head -> the final
                Gaussians (the sketch is kept for an auxiliary loss).

Box sizes, shifts and Gaussian scales unbounded; BOX_INIT only sets where they start.
Opacity = per-slot share of its brightest Gaussian x presence (attention area /
AREA_FULL, at most 1): the attention decides whether a slot shows, never 0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.layers import mlp, shift_colour
from gsod.utils.geometry import SceneFrame, camera_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.004
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Initial Gaussian scale, as a fraction of the initial box (not the current one).
SCALE_FRACTION = 0.1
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
    depth: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """attn (B, K, N), token colours (B, N, 3), view-0 aligned depth (B, 1, H, W), view 0's
    SceneFrames -> anchor_init on the floor, colour there (B, K, 3); scene frame."""
    # Pixel centre of each token (a side x side grid over the image).
    h, w = image_size
    side = int(round(attn.shape[-1] ** 0.5))
    idx = torch.arange(side, device=frame.rot.device, dtype=frame.rot.dtype)
    u = (idx + 0.5) * w / side - 0.5
    v = (idx + 0.5) * h / side - 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    # Back-project with the camera: each token's view-0 ray (B, N, 3), camera depth 1.
    uv = torch.stack([uu, vv], -1).reshape(-1, 2)
    rays = camera_directions(uv, frame.intrinsics) @ frame.rot.mT
    # Lift each token with the depth map, drop it onto the floor z = 0, keep it on the floor.
    grid = ((uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1).expand(depth.shape[0], 1, -1, -1)
    t = F.grid_sample(depth, grid, mode="nearest", align_corners=False)[:, 0, 0].detach()  # (B, N)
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

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(
        self,
        feat: torch.Tensor,
        anchor: torch.Tensor,
        extent: torch.Tensor,
        colour: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """feat (K, G, d), box anchor (K, 2), half sizes / slot colour (K, 3) -> Gaussians (K, G, ...)."""
        raw = self.mlp(feat)
        t = torch.tanh(raw[..., 0:3])  # position in the box, [-1, 1]^3
        xy = anchor[:, None] + extent[:, None, :2] * t[..., :2]
        # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
        lo = BACKGROUND_THICKNESS
        hi = (2.0 * extent[:, 2])[:, None, None]
        mu = torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)

        return {
            "mu": mu,
            "scale": SCALE_FRACTION * BOX_INIT * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]),
            "rgb": shift_colour(colour[:, None], raw[..., 11:14]),  # slot colour + a residual
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }


class DecoderLayer(nn.Module):
    """Cross-attention to the slot tokens, self-attention among the Gaussians, FFN; pre-norm, each
    sub-layer modulated by the slot vector (adaLN-Zero, DiT: shift, scale and gate regressed from
    the slot; zero at first, so every layer starts as the identity).

    Cross-attention first (Mask2Former, LRM): the queries are shared by all slots, so before it a
    self-attention would see the same input for every slot and add nothing slot-specific."""

    def __init__(self, d_model: int, n_heads: int, z_dim: int):
        super().__init__()
        self.modulation = nn.Linear(z_dim, 9 * d_model)  # (shift, scale, gate) x 3 sub-layers
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """q (K, G, d), slot tokens k, v (K, M, d), slot vectors z (K, C) -> (K, G, d)."""
        mod = self.modulation(F.silu(z))[:, None].chunk(9, -1)

        def norm(x: torch.Tensor, i: int) -> torch.Tensor:
            return self.norm(x) * (1 + mod[3 * i + 1]) + mod[3 * i]

        q = q + mod[2] * self.cross_attn(norm(q, 0), k, v, need_weights=False)[0]
        x = norm(q, 1)
        q = q + mod[5] * self.self_attn(x, x, x, need_weights=False)[0]
        return q + mod[8] * self.mlp(norm(q, 2))


class ObjectDecoder(nn.Module):
    """Object slots -> sketch and refined Gaussians, boxes; scene frame."""

    def __init__(
        self,
        z_dim: int,
        gaussians_per_slot: int,
        hidden_dim: int,
        input_size: int,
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
        self.layers = nn.ModuleList(DecoderLayer(d, N_HEADS, z_dim) for _ in range(N_LAYERS))
        self.region = RegionHead(z_dim)
        self.head = ObjectHead(d)
        self.lifter = PixelLifter(z_dim, d, input_size, image_size)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        image: torch.Tensor,
        depth: torch.Tensor,
        frame: SceneFrame,
    ) -> dict:
        """Object slots (B, K, C), their attention (B, K, N), token colours (B, N, 3), view-0
        image (B, 3, H, W) and its aligned depth (B, 1, H, W), view 0's SceneFrames -> {"sketch",
        "refined": Gaussians (B, K, G, ...),
        "box": {"anchor_init" (B, K, 3), "anchor" (B, K, 2), "extent" (B, K, 3)},
        "presence" (B, K)}; scene frame."""
        ctx, box = self._context(slots, attn, colours, depth, frame)
        n = ctx["k"].shape[0]
        sketch, q = self._decode(self.queries.expand(n, -1, -1), ctx)
        unit = box["extent"].mean(-1)  # box size, the unit of the lifter's sampling offsets
        q = self.lifter(q, sketch["mu"], unit, image, depth, attn, frame)  # what each sketch Gaussian sees
        refined, _ = self._decode(q, ctx)
        return {"sketch": sketch, "refined": refined, "box": box, "presence": ctx["presence"].view(ctx["shape"])}

    def _context(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, depth: torch.Tensor, frame: SceneFrame
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        """Per slot, shared by both decodes: its box, tokens, colour and presence (B*K, ...);
        the box also as (B, K, ...)."""
        b, n_slots = slots.shape[:2]
        anchor_init, colour = init_attention_anchor(attn, colours, depth, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        n = slots.shape[0]
        anchor, extent = self.region(slots, anchor_init, ray)
        ctx = {
            "z": slots,  # slot vectors, for the layers' adaLN
            "k": self.norm_kv(self.to_k(slots).view(n, N_TOKENS, self.d)),  # slot tokens
            "v": self.norm_kv(self.to_v(slots).view(n, N_TOKENS, self.d)),
            "anchor": anchor,
            "extent": extent,
            "colour": colour,
            "presence": (attn.mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        return ctx, box

    def _decode(self, q: torch.Tensor, ctx: dict) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """q (B*K, G, d) through the decoder layers (cross-attention to the slot tokens, self-attention,
        FFN; adaLN-Zero from the slot) ->
        Gaussians (B, K, G, ...) in the box, and q after the layers."""
        for layer in self.layers:
            q = layer(q, ctx["k"], ctx["v"], ctx["z"])
        gaussians = self.head(q, ctx["anchor"], ctx["extent"], ctx["colour"])
        # Each slot's brightest Gaussian at its presence.
        opacity = gaussians["opacity"]
        gaussians["opacity"] = opacity / opacity.amax(dim=1, keepdim=True).clamp_min(1e-6) * ctx["presence"][:, None]
        return {name: value.unflatten(0, ctx["shape"]) for name, value in gaussians.items()}, q
