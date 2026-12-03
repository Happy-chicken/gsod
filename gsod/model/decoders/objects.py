"""Object decoder: slot + view 0 (features, depth) -> G Gaussians, refined layer by layer.

Each Gaussian carries two states: a position mu (explicit, scene frame) and a feature x. Each layer
reads view 0 where mu projects, then updates x and moves mu (DETR3D / GaussianFormer style):

1. init      the slot's view-0 pixels (its attention, eroded, where it exceeds 1/2) sampled in proportion,
             lifted with the aligned depth map onto the surface view 0 sees (G_VIS Gaussians), and
             behind it along the same rays, up to a learned per-slot thickness (G_HID Gaussians:
             the back the image cannot show). x = what is read at the pixel + a vis / hid embedding.
             The slot's size r (spread of its surface points) is the unit of offsets, steps, scales.
2. layers    pre-norm, each sub-layer modulated by the slot vector (adaLN-Zero, DiT; zero gates:
             every layer starts as the identity):
               x += ImageRead(x, mu)             deformable read around mu's view-0 pixel (sampling.py)
               x += SelfAttn(x + PE(mu))         among the slot's Gaussians; PE of mu relative to the
                                                 slot centre, recomputed each layer
               x += FFN(x)
               mu += STEP r tanh(Linear(x))      kept above the floor's Gaussians
             mu is detached where it is read (sampling, PE), not in the sum.
3. head      after layer 1 (the sketch, for an auxiliary loss) and the last layer: scale, rotation,
             opacity, colour (the pixel's colour + a residual), SH degree 1.

Opacity = per-slot share of its brightest Gaussian x presence (attention area / AREA_FULL, at most
1). No box constrains the Gaussians: the box returned (opacity-weighted mean +- BOX_SIGMAS std of
the final Gaussians) is for the box loss (compactness) and for display.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS
from gsod.model.decoders.sampling import ImageRead, View
from gsod.model.encoders import UNetEncoder
from gsod.model.layers import mlp, shift_colour
from gsod.utils.geometry import SceneFrame, camera_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.004
# Gaussians on the visible surface; the rest behind it.
VISIBLE_FRACTION = 0.75
# Initial sampling density: eroded attention ** this (lean to the slot's core), soft-masked to
# where the attention exceeds 1/2 (soft step width CORE_SOFTNESS).
SHARPNESS = 2.0
CORE_SOFTNESS = 0.05
# Smallest slot size r (scene units).
R_MIN = 0.01
# Initial thickness behind the surface, units of r.
THICKNESS_INIT = 1.0
# Largest move of mu per layer, units of r.
STEP = 0.5
# Initial Gaussian scale, units of r.
SCALE_INIT = 0.1
# Returned box: mean +- this many std.
BOX_SIGMAS = 2.0
# Transformer: heads, layers; PE frequency bands.
N_HEADS, N_LAYERS, PE_BANDS = 4, 3, 4

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _sunflower(n: int, turn: float) -> torch.Tensor:
    """(n, 2) points filling the cell [-0.5, 0.5]^2's inscribed disc, rotated by turn."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    radius = 0.5 * (i / n).sqrt()
    angle = i * math.pi * (3.0 - math.sqrt(5.0)) + turn
    return torch.stack([radius * angle.cos(), radius * angle.sin()], -1)


def _fourier(x: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3 + 6 PE_BANDS)."""
    freqs = math.pi * 2.0 ** torch.arange(PE_BANDS, device=x.device, dtype=x.dtype)
    angles = (x[..., None] * freqs).flatten(-2)
    return torch.cat([x, angles.sin(), angles.cos()], -1)


def box_corners(centre: torch.Tensor, extent: torch.Tensor) -> torch.Tensor:
    """Centre (..., 3), half sizes (..., 3) -> 8 corners (..., 8, 3); 0-3 bottom, 4-7 top, both
    counter-clockwise; the bottom no lower than the floor."""
    sx = centre.new_tensor([-1.0, 1.0, 1.0, -1.0] * 2)
    sy = centre.new_tensor([-1.0, -1.0, 1.0, 1.0] * 2)
    top = centre.new_tensor([0.0] * 4 + [1.0] * 4)
    x = centre[..., None, 0] + sx * extent[..., None, 0]
    y = centre[..., None, 1] + sy * extent[..., None, 1]
    bottom = (centre[..., 2] - extent[..., 2]).clamp_min(0.0)[..., None]
    z = bottom + top * (centre[..., None, 2] + extent[..., None, 2] - bottom)
    return torch.stack([x, y, z], -1)


class DecoderLayer(nn.Module):
    """ImageRead, self-attention (+ PE(mu)), FFN, each adaLN-Zero modulated by the slot; then mu moves."""

    def __init__(self, d: int, z_dim: int, channels: int):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(z_dim, 9 * d))
        self.norms = nn.ModuleList(nn.LayerNorm(d, elementwise_affine=False) for _ in range(3))
        self.read = ImageRead(d, channels)
        self.pe = nn.Linear(3 + 6 * PE_BANDS, d)
        self.self_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.ffn = mlp(d, 2 * d, d, act=nn.GELU)
        self.norm_step = nn.LayerNorm(d)
        self.to_step = nn.Linear(d, 3)
        with torch.no_grad():
            self.modulation[-1].weight.zero_()  # zero gates: the identity at first
            self.modulation[-1].bias.zero_()
            self.to_step.weight.zero_()
            self.to_step.bias.zero_()

    def forward(self, x: torch.Tensor, mu: torch.Tensor, slot: dict, view: View) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B*K, G, d), mu (B*K, G, 3), slot {"z" (B*K, C), "centre" (B*K, 3), "r" (B*K)} -> x, mu."""
        shape = slot["shape"]
        mod = self.modulation(slot["z"])[:, None].chunk(9, -1)

        def norm(i: int) -> torch.Tensor:
            shift, scale = mod[3 * i], mod[3 * i + 1]
            return self.norms[i](x) * (1 + scale) + shift

        r = slot["r"][:, None, None]
        held = mu.detach()
        x = x + mod[2] * self.read(norm(0), held.unflatten(0, shape), slot["r"].view(shape), view)
        h = norm(1)
        pos = self.pe(_fourier((held - slot["centre"][:, None]) / r))
        x = x + mod[5] * self.self_attn(h + pos, h + pos, h, need_weights=False)[0]
        x = x + mod[8] * self.ffn(norm(2))
        mu = mu + STEP * r * torch.tanh(self.to_step(self.norm_step(x)))
        return x, torch.cat([mu[..., :2], mu[..., 2:].clamp_min(BACKGROUND_THICKNESS)], -1)


class ObjectHead(nn.Module):
    """Gaussian feature, position -> one Gaussian."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mlp = mlp(d, d, 20)  # log scale (3), quaternion (4), opacity, rgb residual (3), sh1 (9)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight.mul_(0.1)
            out.weight[11:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[3] = 1.0  # identity quaternion (wxyz)

    def forward(self, x: torch.Tensor, mu: torch.Tensor, r: torch.Tensor, colour: torch.Tensor) -> dict:
        """x (B*K, G, d), mu (B*K, G, 3), slot sizes r (B*K), pixel colours (B*K, G, 3) -> Gaussians."""
        raw = self.mlp(self.norm(x))
        return {
            "mu": mu,
            "scale": SCALE_INIT * r[:, None, None] * torch.exp(raw[..., 0:3]),
            "quat": F.normalize(raw[..., 3:7], dim=-1),
            "opacity": torch.sigmoid(raw[..., 7]),
            "rgb": shift_colour(colour, raw[..., 8:11]),
            "sh1": raw[..., 11:20].unflatten(-1, (3, 3)),
        }


class ObjectDecoder(nn.Module):
    """Object slots + view 0 -> sketch and final Gaussians, boxes; scene frame."""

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
        g = int(gaussians_per_slot)
        self.n_vis = max(1, round(VISIBLE_FRACTION * g))
        self.n_hid = g - self.n_vis
        d = int(hidden_dim)
        channels = 2 * z_dim + 4  # DINO + U-Net features, rgb, ownership

        self.pixel_encoder = UNetEncoder(z_dim)  # pixel features, s x s
        self.thickness = mlp(z_dim, 64, 1)  # log thickness behind the surface, units of THICKNESS_INIT r
        self.to_content = nn.Linear(channels, d)
        self.kind = nn.Parameter(torch.randn(2, d) * 0.02)  # visible / hidden
        self.layers = nn.ModuleList(DecoderLayer(d, z_dim, channels) for _ in range(N_LAYERS))
        self.head = ObjectHead(d)
        with torch.no_grad():
            self.thickness[-1].weight.zero_()
            self.thickness[-1].bias.zero_()
        # Sub-pixel jitter of the sampled pixels; fractions of the thickness for the hidden ones.
        self.register_buffer("jitter_vis", _sunflower(self.n_vis, 0.0), persistent=False)
        self.register_buffer("jitter_hid", _sunflower(self.n_hid, math.pi / 2), persistent=False)
        frac = ((torch.arange(self.n_hid, dtype=torch.float32) + 1.0) * _GOLDEN) % 1.0
        self.register_buffer("frac_hid", 0.1 + 0.9 * frac, persistent=False)
        self.register_buffer("kind_ids", torch.cat([torch.zeros(self.n_vis), torch.ones(self.n_hid)]).long(), persistent=False)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        features: torch.Tensor,
        image: torch.Tensor,
        depth: torch.Tensor,
        frame: SceneFrame,
    ) -> dict:
        """Object slots (B, K, C), their attention (B, K, s*s), DINO features (B, C, s, s), view-0
        image (B, 3, H, W), its aligned depth (B, 1, H, W), view 0's SceneFrames -> {"sketch",
        "refined": Gaussians (B, K, G, ...), "box": {"centre_init" (B, K, 3), "centre" (B, K, 3),
        "extent" (B, K, 3)}, "presence" (B, K)}; scene frame."""
        b, k = slots.shape[:2]
        side = (self.input_size, self.input_size)
        pixel = self.pixel_encoder(F.interpolate(image, size=side, mode="bilinear", align_corners=False))
        view = View(frame, self.image_size, torch.cat([features, pixel], 1), image, depth, attn.unflatten(-1, side))

        mu, uv, centre, r = self._init_points(slots, attn, depth, frame)
        seen = view.read(uv, depth_mode="nearest")["feat"]  # (B, K, G, channels)
        colour = seen[..., -4:-1].flatten(0, 1)  # the pixel's colour
        x = (self.to_content(seen) + self.kind[self.kind_ids]).flatten(0, 1)  # (B*K, G, d)
        slot = {"z": slots.flatten(0, 1), "centre": centre.flatten(0, 1), "r": r.flatten(), "shape": (b, k)}
        presence = (attn.mean(-1).flatten() / AREA_FULL).clamp(max=1.0)

        mu = mu.flatten(0, 1)
        outputs = []
        for i, layer in enumerate(self.layers):
            x, mu = layer(x, mu, slot, view)
            if i == 0 or i == len(self.layers) - 1:
                outputs.append(self._gaussians(x, mu, slot, colour, presence))
        sketch, refined = outputs[0], outputs[-1]
        return {
            "sketch": sketch,
            "refined": refined,
            "box": {"centre_init": centre, **self._box(refined)},
            "presence": presence.view(b, k),
        }

    def _init_points(
        self, slots: torch.Tensor, attn: torch.Tensor, depth: torch.Tensor, frame: SceneFrame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> initial mu (B, K, G, 3), their view-0 pixels (B, K, G, 2), slot centres (B, K, 3) and
        sizes r (B, K): the slot's pixels lifted onto the depth map's surface, then behind it."""
        b, k, n = attn.shape
        s = self.input_size
        h, w = self.image_size
        cell = depth.new_tensor([w / s, h / s])
        idx = torch.arange(s, device=depth.device, dtype=depth.dtype)
        vv, uu = torch.meshgrid((idx + 0.5) * cell[1] - 0.5, (idx + 0.5) * cell[0] - 0.5, indexing="ij")
        tokens = torch.stack([uu, vv], -1).reshape(n, 2)  # token pixel centres

        def lift(uv: torch.Tensor, extra: torch.Tensor | float = 0.0) -> torch.Tensor:
            """Pixels (B, P, 2) at depth map + extra -> scene-frame points (B, P, 3)."""
            grid = (uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1
            z = F.grid_sample(depth, grid[:, :, None], mode="nearest", align_corners=False)[:, 0, :, 0]
            rays = camera_directions(uv, frame.intrinsics) @ frame.rot.mT  # z_cam = 1
            return frame.origin[:, None] + (z + extra)[..., None] * rays

        with torch.no_grad():
            own = attn.detach().unflatten(-1, (s, s))
            eroded = -F.max_pool2d(-own, 3, stride=1, padding=1)  # away from the slot's edges
            # Only where the slot dominates (ownership > 1/2: no other slot can own more).
            core = eroded**SHARPNESS * torch.sigmoid((eroded - 0.5) / CORE_SOFTNESS)
            density = (core + 1e-6 * own**SHARPNESS).flatten(2)
            density = density / density.sum(-1, keepdim=True)
            points = lift(tokens.expand(b, -1, -1))  # (B, N, 3)
            centre = density @ points
            spread = (density @ points.square() - centre.square()).sum(-1).clamp_min(0.0)
            r = spread.sqrt().clamp_min(R_MIN)

            def pixels(n_pick: int, phase: float, jitter: torch.Tensor) -> torch.Tensor:
                """n_pick pixels per slot, in proportion to the density (stratified) -> (B, K, n_pick, 2)."""
                cdf = density.cumsum(-1)
                u = ((torch.arange(n_pick, device=cdf.device, dtype=cdf.dtype) + phase) / n_pick) * cdf[..., -1:]
                pick = torch.searchsorted(cdf.contiguous(), u.contiguous()).clamp(max=n - 1)
                return tokens[pick] + jitter * cell

            uv_vis = pixels(self.n_vis, 0.5, self.jitter_vis)
            uv_hid = pixels(self.n_hid, 0.25, self.jitter_hid)

        mu_vis = lift(uv_vis.flatten(1, 2)).detach()
        thickness = THICKNESS_INIT * r * torch.exp(self.thickness(slots)[..., 0])  # (B, K), learned
        extra = (self.frac_hid * thickness[..., None]).flatten(1)
        mu_hid = lift(uv_hid.flatten(1, 2).detach(), extra)
        mu = torch.cat([mu_vis.view(b, k, self.n_vis, 3), mu_hid.view(b, k, self.n_hid, 3)], 2)
        mu = torch.cat([mu[..., :2], mu[..., 2:].clamp_min(BACKGROUND_THICKNESS)], -1)
        return mu, torch.cat([uv_vis, uv_hid], 2), centre, r

    def _gaussians(self, x: torch.Tensor, mu: torch.Tensor, slot: dict, colour: torch.Tensor, presence) -> dict:
        """-> Gaussians (B, K, G, ...); each slot's brightest at its presence."""
        gaussians = self.head(x, mu, slot["r"], colour)
        opacity = gaussians["opacity"]
        gaussians["opacity"] = opacity / opacity.amax(dim=1, keepdim=True).clamp_min(1e-6) * presence[:, None]
        return {name: value.unflatten(0, slot["shape"]) for name, value in gaussians.items()}

    @staticmethod
    def _box(gaussians: dict) -> dict[str, torch.Tensor]:
        """Opacity-weighted mean and BOX_SIGMAS std of each slot's Gaussians -> centre, half sizes (B, K, 3)."""
        weight = gaussians["opacity"].detach()[..., None]
        weight = weight / weight.sum(2, keepdim=True).clamp_min(1e-8)
        centre = (weight * gaussians["mu"]).sum(2)
        var = (weight * (gaussians["mu"] - centre[:, :, None]).square()).sum(2)
        return {"centre": centre, "extent": BOX_SIGMAS * (var + 1e-10).sqrt()}
