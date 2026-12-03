"""Object decoder: slot -> sketch Gaussians from the slot alone -> refined from view 0.

1. place   the slot's attention over view 0's tokens, lifted with the aligned depth map: its
           attention-weighted centre c, spread r (its position and size; gradients reach the
           attention) and mean colour.
2. sketch  G learned queries, SKETCH_LAYERS x [self-attention, FFN], each adaLN-Zero modulated by
           the slot vector (DiT) -> head: mu = c + MU_RANGE r tanh(.), colour = the slot's mean
           colour + a residual. Nothing is read per pixel: what the sketch draws must come through
           the slot, so the slots must split the scene.
3. refine  each sketch Gaussian keeps its feature x and position mu; REFINE_LAYERS x
             x += ImageRead(x, mu)            deformable read around mu's view-0 pixel (sampling.py)
             x += SelfAttn(x + PE(mu))        among the slot's Gaussians; PE relative to c, in units of r
             x += FFN(x)
             mu += STEP r tanh(Linear(x))
           each sub-layer adaLN-Zero modulated by the slot (zero gates: the identity at first, so the
           refined Gaussians start as the sketch); mu is detached where it is read -> head.

Opacity = per-slot share of its brightest Gaussian x presence (attention area / AREA_FULL, at most
1). Gaussians stay above the floor's. "extent": the opacity-weighted std of each slot's final
Gaussians (for the spread loss, which keeps objects compact).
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
# Placement weights tokens by attn ** this (lean to the slot's core).
SHARPNESS = 2.0
# Smallest slot size r (scene units).
R_MIN = 0.01
# Sketch Gaussians within c +- MU_RANGE r.
MU_RANGE = 1.5
# Largest refine move of mu per layer, units of r.
STEP = 0.25
# Initial Gaussian scale, units of r.
SCALE_INIT = 0.1
# Transformer: heads, layers; PE frequency bands.
N_HEADS, SKETCH_LAYERS, REFINE_LAYERS, PE_BANDS = 4, 2, 2, 4


def _fourier(x: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3 + 6 PE_BANDS)."""
    freqs = math.pi * 2.0 ** torch.arange(PE_BANDS, device=x.device, dtype=x.dtype)
    angles = (x[..., None] * freqs).flatten(-2)
    return torch.cat([x, angles.sin(), angles.cos()], -1)


class AdaLN(nn.Module):
    """Slot vector -> (shift, scale, gate) per sub-layer; zero at first (adaLN-Zero)."""

    def __init__(self, z_dim: int, d: int, n_sub: int):
        super().__init__()
        self.n = 3 * n_sub
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.linear = nn.Linear(z_dim, self.n * d)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        return list(self.linear(F.silu(z))[:, None].chunk(self.n, -1))

    def modulate(self, x: torch.Tensor, mod: list[torch.Tensor], i: int) -> torch.Tensor:
        return self.norm(x) * (1 + mod[3 * i + 1]) + mod[3 * i]


class SketchLayer(nn.Module):
    """Self-attention, FFN; adaLN-Zero modulated by the slot."""

    def __init__(self, d: int, z_dim: int):
        super().__init__()
        self.ada = AdaLN(z_dim, d, 2)
        self.self_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.ffn = mlp(d, 2 * d, d, act=nn.GELU)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        mod = self.ada(z)
        h = self.ada.modulate(x, mod, 0)
        x = x + mod[2] * self.self_attn(h, h, h, need_weights=False)[0]
        return x + mod[5] * self.ffn(self.ada.modulate(x, mod, 1))


class RefineLayer(nn.Module):
    """ImageRead, self-attention (+ PE(mu)), FFN, adaLN-Zero modulated by the slot; then mu moves."""

    def __init__(self, d: int, z_dim: int, channels: int):
        super().__init__()
        self.ada = AdaLN(z_dim, d, 3)
        self.read = ImageRead(d, channels)
        self.pe = nn.Linear(3 + 6 * PE_BANDS, d)
        self.self_attn = nn.MultiheadAttention(d, N_HEADS, batch_first=True)
        self.ffn = mlp(d, 2 * d, d, act=nn.GELU)
        self.norm_step = nn.LayerNorm(d)
        self.to_step = nn.Linear(d, 3)
        nn.init.zeros_(self.to_step.weight)
        nn.init.zeros_(self.to_step.bias)

    def forward(self, x: torch.Tensor, mu: torch.Tensor, slot: dict, view: View) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B*K, G, d), mu (B*K, G, 3), slot {"z" (B*K, C), "centre" (B*K, 3), "r" (B*K)} -> x, mu."""
        mod = self.ada(slot["z"])
        r = slot["r"][:, None, None]
        held = mu.detach()
        h = self.ada.modulate(x, mod, 0)
        x = x + mod[2] * self.read(h, held.unflatten(0, slot["shape"]), slot["r"].view(slot["shape"]), view)
        h = self.ada.modulate(x, mod, 1)
        pos = self.pe(_fourier((held - slot["centre"][:, None]) / r))
        x = x + mod[5] * self.self_attn(h + pos, h + pos, h, need_weights=False)[0]
        x = x + mod[8] * self.ffn(self.ada.modulate(x, mod, 2))
        return x, _above_floor(mu + STEP * r * torch.tanh(self.to_step(self.norm_step(x))))


def _above_floor(mu: torch.Tensor) -> torch.Tensor:
    return torch.cat([mu[..., :2], mu[..., 2:].clamp_min(BACKGROUND_THICKNESS)], -1)


class ObjectHead(nn.Module):
    """Gaussian feature -> scale, rotation, opacity, colour, SH degree 1 (and a sketch position)."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mlp = mlp(d, d, 23)  # position (3), log scale (3), quaternion (4), opacity, rgb residual (3), sh1 (9)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(self, x: torch.Tensor, slot: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """x (B*K, G, d) -> position in [-1, 1]^3 (units of MU_RANGE r about the centre), Gaussians."""
        raw = self.mlp(self.norm(x))
        return torch.tanh(raw[..., 0:3]), {
            "scale": SCALE_INIT * slot["r"][:, None, None] * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]),
            "rgb": shift_colour(slot["colour"][:, None], raw[..., 11:14]),
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }


class ObjectDecoder(nn.Module):
    """Object slots + view 0 -> sketch and refined Gaussians; scene frame."""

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
        channels = 2 * z_dim + 4  # DINO + U-Net features, rgb, ownership

        self.queries = nn.Parameter(torch.randn(int(gaussians_per_slot), d))
        self.sketch_layers = nn.ModuleList(SketchLayer(d, z_dim) for _ in range(SKETCH_LAYERS))
        self.pixel_encoder = UNetEncoder(z_dim)  # pixel features for the refine, s x s
        self.refine_layers = nn.ModuleList(RefineLayer(d, z_dim, channels) for _ in range(REFINE_LAYERS))
        self.head = ObjectHead(d)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        features: torch.Tensor,
        image: torch.Tensor,
        depth: torch.Tensor,
        frame: SceneFrame,
    ) -> dict:
        """Object slots (B, K, C), their attention (B, K, s*s), token colours (B, s*s, 3), DINO features
        (B, C, s, s), view-0 image (B, 3, H, W), its aligned depth (B, 1, H, W), view 0's SceneFrames
        -> {"sketch", "refined": Gaussians (B, K, G, ...), "extent" (B, K, 3), "presence" (B, K)};
        scene frame."""
        b, k = slots.shape[:2]
        centre, r, colour = self._place(attn, colours, depth, frame)
        presence = (attn.mean(-1).flatten() / AREA_FULL).clamp(max=1.0)
        slot = {
            "z": slots.flatten(0, 1),
            "centre": centre.flatten(0, 1),
            "r": r.flatten(),
            "colour": colour.flatten(0, 1),
            "shape": (b, k),
        }

        # Sketch: the slot alone.
        x = self.queries.expand(b * k, -1, -1)
        for layer in self.sketch_layers:
            x = layer(x, slot["z"])
        t, sketch = self.head(x, slot)
        mu = _above_floor(slot["centre"][:, None] + MU_RANGE * slot["r"][:, None, None] * t)
        sketch = self._finish(sketch, mu, slot, presence)

        # Refine: read view 0 where the sketch Gaussians are.
        side = (self.input_size, self.input_size)
        pixel = self.pixel_encoder(F.interpolate(image, size=side, mode="bilinear", align_corners=False))
        view = View(frame, self.image_size, torch.cat([features, pixel], 1), image, depth, attn.unflatten(-1, side))
        for layer in self.refine_layers:
            x, mu = layer(x, mu, slot, view)
        refined = self._finish(self.head(x, slot)[1], mu, slot, presence)
        return {"sketch": sketch, "refined": refined, "extent": self._extent(refined), "presence": presence.view(b, k)}

    def _place(
        self, attn: torch.Tensor, colours: torch.Tensor, depth: torch.Tensor, frame: SceneFrame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> each slot's centre (B, K, 3), size r (B, K), colour (B, K, 3): its view-0 tokens lifted
        with the depth map, weighted by attn ** SHARPNESS (normalised)."""
        b, k, n = attn.shape
        s = self.input_size
        h, w = self.image_size
        with torch.no_grad():
            idx = torch.arange(s, device=depth.device, dtype=depth.dtype)
            vv, uu = torch.meshgrid((idx + 0.5) * h / s - 0.5, (idx + 0.5) * w / s - 0.5, indexing="ij")
            uv = torch.stack([uu, vv], -1).reshape(1, n, 2).expand(b, -1, -1)
            grid = (uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1
            z = F.grid_sample(depth, grid[:, :, None], mode="nearest", align_corners=False)[:, 0, :, 0]
            rays = camera_directions(uv, frame.intrinsics) @ frame.rot.mT  # z_cam = 1
            points = frame.origin[:, None] + z[..., None] * rays  # (B, N, 3)
        p = (SHARPNESS * attn.clamp_min(1e-8).log()).softmax(-1)
        centre = p @ points
        spread = (p @ points.square() - centre.square()).sum(-1).clamp_min(0.0)
        r = (spread + R_MIN**2).sqrt()
        return centre, r, p @ colours

    @staticmethod
    def _finish(gaussians: dict, mu: torch.Tensor, slot: dict, presence: torch.Tensor) -> dict:
        """+ mu; each slot's brightest Gaussian at its presence -> (B, K, G, ...)."""
        gaussians["mu"] = mu
        opacity = gaussians["opacity"]
        gaussians["opacity"] = opacity / opacity.amax(dim=1, keepdim=True).clamp_min(1e-6) * presence[:, None]
        return {name: value.unflatten(0, slot["shape"]) for name, value in gaussians.items()}

    @staticmethod
    def _extent(gaussians: dict) -> torch.Tensor:
        """Opacity-weighted std of each slot's Gaussians (B, K, 3)."""
        weight = gaussians["opacity"].detach()[..., None]
        weight = weight / weight.sum(2, keepdim=True).clamp_min(1e-8)
        centre = (weight * gaussians["mu"]).sum(2, keepdim=True)
        return ((weight * (gaussians["mu"] - centre).square()).sum(2) + 1e-10).sqrt()
