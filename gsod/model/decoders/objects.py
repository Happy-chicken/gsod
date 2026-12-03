"""Object decoder: slot -> a box standing on the floor -> G Gaussians in it: a sketch from the
slot, then refined layer by layer from what view 0 shows.

1. box init     the slot's view-0 tokens lifted with the aligned depth map (pretrained monocular
                depth, encoders/depth.py), weighted by the attention (eroded) ** SHARPNESS:
                anchor_init = their mean
                dropped onto the floor; half sizes = BOX_SIGMAS std in x, y; height = their mean +
                BOX_SIGMAS std above the floor. Gradients reach the attention, not the depth.
2. box          RegionHead: anchor = anchor_init + learned shift along / across view 0's ray (on
                the floor; mostly the back the image cannot show), half sizes = initial ones x a
                learned factor; both zero at first. The box spans x, y: anchor +- (ex, ey),
                z: [0, 2 ez]. It is the object's handle: Gaussians live in its coordinates.
3. sketch       G learned queries through the decoder layers (cross-attention to the slot's
                tokens, self-attention, FFN; each adaLN-Zero modulated by the slot vector) ->
                ObjectHead: u, the pre-tanh position in the box, and the rest of each Gaussian.
                Nothing is read per pixel.
4. refine       REFINE_LAYERS x RefineLayer: each Gaussian reads view 0 around its
                pixel (features, rgb, ownership, depth relative to the depth map), self-attention
                with PE of its box position, FFN, adaLN-Zero from the slot; u moves (at most STEP
                per layer). Then ObjectHead on the refined features, position tanh(u): still in the
                box. The identity at first: refined = sketch. The sketch keeps an auxiliary loss.

Box sizes, shifts and Gaussian scales unbounded. Opacity = per-slot share of its brightest
Gaussian x presence (attention area / AREA_FULL, at most 1): the attention decides whether a slot
shows, never 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.encoders import UNetEncoder
from gsod.model.layers import mlp, shift_colour
from gsod.utils.geometry import SceneFrame, camera_directions, project

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.004
# Initial box: half sizes BOX_SIGMAS std of the lifted points (sqrt 3: a uniform spread's half
# width), at least BOX_MIN (units of R).
BOX_SIGMAS = 3.0**0.5
BOX_MIN = 0.05
# Initial Gaussian scale, as a fraction of the initial box's mean half size.
SCALE_FRACTION = 0.1
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, slot tokens, sketch layers, refine layers; RegionHead MLP width.
N_HEADS, N_TOKENS, N_LAYERS, REFINE_LAYERS = 4, 8, 2, 2
REGION_HIDDEN = 64


# Refine: image reads and moves.
N_POINTS = 4  # points each Gaussian reads per layer
OFFSET_INIT = 0.1  # initial ring radius, units of the box size projected at the Gaussian's depth
MIN_DEPTH = 1e-3  # in front of the camera (scene units)
MASKED = -1e4  # weight logit of an invalid point
STEP = 0.5  # largest move per layer of u, the pre-tanh position in the box
PE_BANDS = 4  # PE of the box position


# The box init weights tokens by attn ** this (lean to the stronger core).
SHARPNESS = 2.0


def init_box(
    attn: torch.Tensor,
    colours: torch.Tensor,
    depth: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """attn (B, K, N), token colours (B, N, 3), view-0 aligned depth (B, 1, H, W), view 0's
    SceneFrames -> anchor_init on the floor (B, K, 3), initial half sizes (B, K, 3), colour
    (B, K, 3); scene frame."""
    # Pixel centre of each token (a side x side grid over the image).
    h, w = image_size
    side = int(round(attn.shape[-1] ** 0.5))
    idx = torch.arange(side, device=frame.rot.device, dtype=frame.rot.dtype)
    u = (idx + 0.5) * w / side - 0.5
    v = (idx + 0.5) * h / side - 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uv = torch.stack([uu, vv], -1).reshape(-1, 2)
    with torch.no_grad():  # each token lifted with the depth map (B, N, 3), kept in the scene
        rays = camera_directions(uv, frame.intrinsics) @ frame.rot.mT  # camera depth 1
        grid = ((uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1).expand(depth.shape[0], 1, -1, -1)
        t = F.grid_sample(depth, grid, mode="nearest", align_corners=False)[:, 0, 0]  # (B, N)
        points = frame.origin[:, None] + t[..., None] * rays
        xy = points[..., :2].clamp(-FLOOR_HALF, FLOOR_HALF)
        height = points[..., 2:].clamp(0.0, 2.0 * FLOOR_HALF)
        points = torch.cat([xy, height], -1)
    # Away from the slot's edges (3x3 min of its attention), where depth mixes object and floor.
    own = attn.unflatten(-1, (side, side))
    eroded = -F.max_pool2d(-own, 3, stride=1, padding=1).flatten(2)
    p = (SHARPNESS * eroded.clamp_min(1e-8).log()).softmax(dim=-1)
    mean = p @ points
    std = (p @ points.square() - mean.square()).clamp_min(0.0).sqrt()
    half_xy = BOX_SIGMAS * std[..., :2]
    half_z = 0.5 * (mean[..., 2:] + BOX_SIGMAS * std[..., 2:])  # the box spans [0, 2 ez]
    extent = torch.cat([half_xy, half_z], -1).clamp_min(BOX_MIN)
    anchor = torch.cat([mean[..., :2], torch.zeros_like(mean[..., 2:])], -1)
    return anchor, extent, p @ colours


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
    ray (units of the initial box's mean half size), half sizes = initial ones x
    exp(.); zero at first (the initial box)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, REGION_HIDDEN, 5)  # shift along, shift across, log (ex, ey, ez)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(
        self, slots: torch.Tensor, anchor_init: torch.Tensor, extent_init: torch.Tensor, ray: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """slots (K, C), anchor_init, initial half sizes, ray (K, 3) -> anchor on the floor (K, 2),
        half sizes (K, 3)."""
        raw = self.mlp(slots)
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = extent_init.mean(-1, keepdim=True) * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        extent = extent_init * torch.exp(raw[:, 2:])
        return anchor, extent


class ObjectHead(nn.Module):
    """Gaussian feature -> one Gaussian in the box (its pre-tanh box position u from the feature,
    or given)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    @staticmethod
    def position(u: torch.Tensor, anchor: torch.Tensor, extent: torch.Tensor) -> torch.Tensor:
        """Pre-tanh box positions u (K, G, 3), box anchor (K, 2), half sizes (K, 3) -> centres (K, G, 3)."""
        t = torch.tanh(u)  # position in the box, [-1, 1]^3
        xy = anchor[:, None] + extent[:, None, :2] * t[..., :2]
        # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
        lo = BACKGROUND_THICKNESS
        hi = (2.0 * extent[:, 2])[:, None, None]
        return torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)

    def forward(
        self,
        feat: torch.Tensor,
        anchor: torch.Tensor,
        extent: torch.Tensor,
        scale_unit: torch.Tensor,
        colour: torch.Tensor,
        u: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """feat (K, G, d), box anchor (K, 2), half sizes (K, 3), Gaussian scale unit (K), slot colour
        (K, 3)[, u (K, G, 3)] -> Gaussians (K, G, ...), u."""
        raw = self.mlp(feat)
        if u is None:
            u = raw[..., 0:3]
        return {
            "mu": self.position(u, anchor, extent),
            "scale": SCALE_FRACTION * scale_unit[:, None, None] * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]),
            "rgb": shift_colour(colour[:, None], raw[..., 11:14]),  # slot colour + a residual
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }, u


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


# -- refine --------------------------------------------------------------------


def sample_view(
    mu: torch.Tensor,
    offsets: torch.Tensor,
    unit: torch.Tensor,
    view: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian centres mu (B, K, G, 3), offsets (B, K, G, M, 2) in units of the slot's box size unit
    (B, K) projected at the centre's depth, view {"frame", "image_size", "enc" (B, C, s, s), "image"
    (B, 3, H, W), "depth" (B, 1, H, W), "attn" (B, K, s, s)} -> [features, rgb, its slot's ownership,
    depth relative to the depth map (tanh, box units)] (B, K, G, M, C + 5), 0 where invalid; valid
    (B, K, G, M): in the image, centre in front of the camera."""
    frame = view["frame"]
    b, k, g, m = offsets.shape[:4]
    h, w = view["image_size"]
    cam = (mu.flatten(1, 2).detach() - frame.origin[:, None]) @ frame.rot  # (B, N, 3)
    uv, z = project(cam, frame.intrinsics), cam[..., 2]
    unit = unit.detach().repeat_interleave(g, 1)  # (B, N)
    unit_pix = frame.intrinsics[:, None, 0, 0] * unit / z.clamp_min(MIN_DEPTH)
    points = uv[:, :, None] + offsets.flatten(1, 2) * unit_pix[..., None, None]  # (B, N, M, 2)
    grid = (points + 0.5) / mu.new_tensor([w, h]) * 2 - 1  # pixel centres at integers
    valid = (grid.abs() <= 1).all(-1) & (z[..., None] > MIN_DEPTH)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=mu.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(view["attn"]).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    # Behind (> 0) or in front of (< 0) the surface the depth map sees there.
    rel = torch.tanh((z[..., None] - sample(view["depth"])[..., 0]) / unit[..., None])[..., None]
    samples = torch.cat([sample(view["enc"]), sample(view["image"]), ownership, rel], -1) * valid[..., None]
    return samples.unflatten(1, (k, g)), valid.unflatten(1, (k, g))


class ImageRead(nn.Module):
    """x (B*K, G, d), centres (B, K, G, 3), box sizes (B, K), view -> what each Gaussian reads (B*K, G, d)."""

    def __init__(self, d: int, channels: int):
        super().__init__()
        self.to_offsets = nn.Linear(d, N_POINTS * 2)
        self.to_weights = nn.Linear(d, N_POINTS)
        self.to_value = nn.Linear(channels + 1, d)  # + the valid fraction
        angle = torch.arange(N_POINTS) * 2 * math.pi / N_POINTS
        with torch.no_grad():  # a ring at first: points that start equal would stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(OFFSET_INIT * torch.stack([angle.cos(), angle.sin()], -1).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()

    def forward(self, x: torch.Tensor, mu: torch.Tensor, unit: torch.Tensor, view: dict) -> torch.Tensor:
        shape = mu.shape[:2]
        offsets = self.to_offsets(x).unflatten(-1, (N_POINTS, 2)).unflatten(0, shape)  # (B, K, G, M, 2)
        samples, valid = sample_view(mu, offsets, unit, view)
        logits = self.to_weights(x).unflatten(0, shape).masked_fill(~valid, MASKED)
        weights = logits.softmax(-1) * valid  # all invalid: 0
        read = torch.cat([(weights[..., None] * samples).sum(-2), weights.sum(-1, keepdim=True)], -1)
        return self.to_value(read.flatten(0, 1))


def _fourier(x: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3 + 6 PE_BANDS)."""
    freqs = math.pi * 2.0 ** torch.arange(PE_BANDS, device=x.device, dtype=x.dtype)
    angles = (x[..., None] * freqs).flatten(-2)
    return torch.cat([x, angles.sin(), angles.cos()], -1)


class RefineLayer(nn.Module):
    """ImageRead, self-attention (+ PE of the position in the box), FFN, adaLN-Zero modulated by the
    slot; then the position in the box moves."""

    def __init__(self, d: int, n_heads: int, z_dim: int, channels: int):
        super().__init__()
        self.modulation = nn.Linear(z_dim, 9 * d)  # (shift, scale, gate) x 3 sub-layers
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.read = ImageRead(d, channels)
        self.pe = nn.Linear(3 + 6 * PE_BANDS, d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.mlp = mlp(d, 2 * d, d, act=nn.GELU)
        self.norm_step = nn.LayerNorm(d)
        self.to_step = nn.Linear(d, 3)
        for layer in (self.modulation, self.to_step):  # the identity at first
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self, x: torch.Tensor, u: torch.Tensor, mu: torch.Tensor, unit: torch.Tensor, z: torch.Tensor, view: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B*K, G, d), pre-tanh box positions u (B*K, G, 3), centres mu (B, K, G, 3), box sizes
        unit (B, K), slot vectors z (B*K, C) -> x, u."""
        mod = self.modulation(F.silu(z))[:, None].chunk(9, -1)

        def norm(y: torch.Tensor, i: int) -> torch.Tensor:
            return self.norm(y) * (1 + mod[3 * i + 1]) + mod[3 * i]

        x = x + mod[2] * self.read(norm(x, 0), mu.detach(), unit, view)
        h = norm(x, 1)
        pos = self.pe(_fourier(torch.tanh(u.detach())))
        x = x + mod[5] * self.self_attn(h + pos, h + pos, h, need_weights=False)[0]
        x = x + mod[8] * self.mlp(norm(x, 2))
        return x, u + STEP * torch.tanh(self.to_step(self.norm_step(x)))


class ObjectDecoder(nn.Module):
    """Object slots + view 0 -> sketch and refined Gaussians, boxes; scene frame."""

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
        self.input_size = input_size
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d) * QUERY_STD)
        self.to_k = nn.Linear(z_dim, N_TOKENS * d)
        self.to_v = nn.Linear(z_dim, N_TOKENS * d)
        self.norm_kv = nn.LayerNorm(d)
        self.layers = nn.ModuleList(DecoderLayer(d, N_HEADS, z_dim) for _ in range(N_LAYERS))
        self.region = RegionHead(z_dim)
        self.head = ObjectHead(d)
        self.pixel_encoder = UNetEncoder(z_dim)  # pixel features for the refine, s x s
        channels = z_dim + 5  # pixel features, rgb, ownership, relative depth
        self.refine_layers = nn.ModuleList(RefineLayer(d, N_HEADS, z_dim, channels) for _ in range(REFINE_LAYERS))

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
        "refined": Gaussians (B, K, G, ...), "box": {"anchor_init" (B, K, 3), "anchor" (B, K, 2),
        "extent" (B, K, 3)}, "presence" (B, K)}; scene frame."""
        ctx, box = self._context(slots, attn, colours, depth, frame)

        # Sketch: the slot alone.
        q = self.queries.expand(ctx["k"].shape[0], -1, -1)
        for layer in self.layers:
            q = layer(q, ctx["k"], ctx["v"], ctx["z"])
        sketch, u = self._gaussians(q, ctx)

        # Refine: each Gaussian reads view 0 around its pixel; it stays in its box.
        side = (self.input_size, self.input_size)
        view = {
            "frame": frame,
            "image_size": self.image_size,
            "enc": self.pixel_encoder(F.interpolate(image, size=side, mode="bilinear", align_corners=False)),
            "image": image,
            "depth": depth,
            "attn": attn.unflatten(-1, side),
        }
        unit = box["extent"].mean(-1)  # box size: the unit of the sampling offsets
        mu = sketch["mu"]
        for layer in self.refine_layers:
            q, u = layer(q, u, mu, unit, ctx["z"], view)
            mu = self.head.position(u, ctx["anchor"], ctx["extent"]).unflatten(0, ctx["shape"])
        refined, _ = self._gaussians(q, ctx, u)
        return {"sketch": sketch, "refined": refined, "box": box, "presence": ctx["presence"].view(ctx["shape"])}

    def _context(
        self, slots: torch.Tensor, attn: torch.Tensor, colours: torch.Tensor, depth: torch.Tensor, frame: SceneFrame
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        """Per slot: its box, tokens, colour and presence (B*K, ...); the box also as (B, K, ...)."""
        b, n_slots = slots.shape[:2]
        anchor_init, extent_init, colour = init_box(attn, colours, depth, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        flat = (x.flatten(0, 1) for x in (slots, anchor_init, extent_init, ray, colour))
        slots, anchor_init, extent_init, ray, colour = flat
        n = slots.shape[0]
        anchor, extent = self.region(slots, anchor_init, extent_init, ray)
        ctx = {
            "z": slots,  # slot vectors, for the layers' adaLN
            "k": self.norm_kv(self.to_k(slots).view(n, N_TOKENS, self.d)),  # slot tokens
            "v": self.norm_kv(self.to_v(slots).view(n, N_TOKENS, self.d)),
            "anchor": anchor,
            "extent": extent,
            "scale_unit": extent_init.mean(-1),
            "colour": colour,
            "presence": (attn.mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        return ctx, box

    def _gaussians(
        self, q: torch.Tensor, ctx: dict, u: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Features q (B*K, G, d)[, box positions u] -> Gaussians (B, K, G, ...) in the box, u."""
        gaussians, u = self.head(q, ctx["anchor"], ctx["extent"], ctx["scale_unit"], ctx["colour"], u)
        # Each slot's brightest Gaussian at its presence.
        opacity = gaussians["opacity"]
        gaussians["opacity"] = opacity / opacity.amax(dim=1, keepdim=True).clamp_min(1e-6) * ctx["presence"][:, None]
        return {name: value.unflatten(0, ctx["shape"]) for name, value in gaussians.items()}, u
