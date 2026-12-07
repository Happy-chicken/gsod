"""Object decoder: slot -> a box standing on the floor -> N_GAUSSIANS Gaussians in it.

1. box        RegionHead: anchor = anchor_init + a shift along / across the ray, half sizes (ex, ey, ez);
              x, y: anchor +- (ex, ey), z: [0, 2 ez]. Gaussians in box coordinates p, through tanh.
2. stages     SketchLayer (learned queries modulated by the slot) -> RefineLayer (reads view 0); each with its
              own ObjectHead and its own render (DETR's decoder layers and aux losses).

Scale = one view-0 pixel + box mean half size / sqrt(G) x exp(raw) (G Gaussians tile the box).
Opacity x presence (given: the slot's attention area, gsod.AREA_FULL): the attention decides whether a slot shows.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import TransformerLayer, colour_logit, mlp, zero_last
from gsod.model.decoders.lifter import PixelLifter
from gsod.structures.box import Box
from gsod.structures.frame import SceneFrame, pixel_size
from gsod.structures.object import Appearance, Geometry, Object
from gsod.utils.geometry import camera_directions

# Gaussians per slot.
N_GAUSSIANS = 128
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned queries (how far apart Gaussians start).
QUERY_STD = 2.0
# Transformer: heads, the sketch's layers; RegionHead MLP width.
N_HEADS, N_SKETCH_LAYERS = 4, 2
REGION_HIDDEN = 64
# ObjectHead's output: position (box coordinates), log-scales, quaternion (wxyz), opacity, colour residual, SH1.
POSITION, LOG_SCALE, QUAT, OPACITY = slice(0, 3), slice(3, 6), slice(6, 10), 10
COLOUR, SH1 = slice(11, 14), slice(14, 23)
HEAD_OUT = SH1.stop
# Initial weight of the ObjectHead's non-position outputs (small, not zero: Gaussians differ at first).
HEAD_INIT = 0.1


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


class RegionHead(nn.Module):
    """Slot -> the box: anchor = anchor_init + shift along / across view 0's ray, half sizes; units of
    BOX_INIT, zero at first (a box of half side BOX_INIT at anchor_init)."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = zero_last(mlp(z_dim, REGION_HIDDEN, 5))  # shift along, shift across, log (ex, ey, ez)

    def forward(self, slots: torch.Tensor, anchor_init: torch.Tensor, ray: torch.Tensor) -> Box:
        """slots (K, C), anchor_init, ray (K, 3) -> the box (K, ...)."""
        raw = self.mlp(slots)
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = BOX_INIT * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        return Box(anchor_init, anchor, BOX_INIT * torch.exp(raw[:, 2:]))


class ObjectHead(nn.Module):
    """Gaussian token -> one Gaussian."""

    def __init__(self, d: int, residual: bool = False):
        """residual: the position starts where the previous stage left it."""
        super().__init__()
        self.mlp = mlp(d, d, HEAD_OUT)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[POSITION].zero_()
            out.weight[LOG_SCALE.start :].mul_(HEAD_INIT)
            out.weight[SH1].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[QUAT.start] = 1.0  # the identity rotation

    def forward(self, q: torch.Tensor, state: dict, frame: SceneFrame, prev: torch.Tensor | None = None) -> Object:
        """Tokens (B*K, G, d), where the previous stage left p (B*K, G, 3) or None -> the Gaussians (B*K, G, ...)."""
        raw = self.mlp(q)
        p = raw[..., POSITION] if prev is None else prev + raw[..., POSITION]
        mu = state["box"].position(p, BACKGROUND_THICKNESS)  # above the floor's Gaussians
        pixel = pixel_size(mu.unflatten(0, state["shape"]).flatten(1, 2), frame).view_as(mu[..., :1])
        unit = state["box"].extent.mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # G Gaussians tile the box
        appearance = Appearance(
            scale=pixel + unit * torch.exp(raw[..., LOG_SCALE]),
            colour=state["colour"] + raw[..., COLOUR],  # the slot's colour + a residual (logits)
            sh1=raw[..., SH1].unflatten(-1, (3, 3)),
            opacity=torch.sigmoid(raw[..., OPACITY]) * state["presence"][:, None],
        )
        return Object(Geometry(p=p, mu=mu, quat=F.normalize(raw[..., QUAT], dim=-1)), appearance)


class SketchLayer(nn.Module):
    """The learned queries, modulated by the slot (adaLN, the slot's only way in: shift and scale of the queries'
    norm, zero at first) -> N_SKETCH_LAYERS TransformerLayers."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Linear(z_dim, 2 * d)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.layers = nn.ModuleList(TransformerLayer(d, N_HEADS) for _ in range(N_SKETCH_LAYERS))

    def forward(self, queries: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Learned queries (G, d), slots (B*K, C) -> tokens (B*K, G, d)."""
        shift, scale = self.modulation(slots)[:, None].chunk(2, -1)
        x = self.norm(queries) * (1 + scale) + shift
        for layer in self.layers:
            x = layer(x)
        return x


class RefineLayer(nn.Module):
    """q + what each Gaussian reads of its own slot in view 0 (PixelLifter) -> a TransformerLayer whose
    self-attention knows where each Gaussian is (box coordinates, size against the box)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log(scale / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(self, q: torch.Tensor, prev: Object, state: dict, view: dict) -> torch.Tensor:
        """Tokens (B*K, G, d), the previous stage; view 0's {"features", "attn", "frame"} -> tokens (B*K, G, d)."""
        gaussians = prev.unflatten(state["shape"]).gaussians()
        q = q + self.lifter(q, gaussians, gaussians, **view)  # each hidden by its own object's Gaussians in front
        size = (prev.appearance.scale / state["box"].extent[:, None]).log()
        return self.layer(q, self.pos_embed(torch.cat([torch.tanh(prev.geometry.p), size], -1).detach()))


class ObjectDecoder(nn.Module):
    """Object slots -> box -> SketchLayer -> RefineLayer, scene frame."""

    def __init__(
        self,
        z_dim: int,
        hidden_dim: int,
        image_size: tuple[int, int],
    ):
        super().__init__()
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(N_GAUSSIANS, d) * QUERY_STD)
        self.region = RegionHead(z_dim)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), ObjectHead(d)
        self.refine_layer, self.refine_head = RefineLayer(z_dim, d, image_size), ObjectHead(d, residual=True)

    def forward(
        self,
        slots: torch.Tensor,
        presence: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        features: torch.Tensor,
    ) -> tuple[list[Object], Box]:
        """Slots (B, K, C), presence (B, K), attention (B, K, N), token colours (B, N, 3), view 0 -> [sketch,
        refined], the box (B, K, ...)."""
        b, n_slots = slots.shape[:2]
        side = math.isqrt(attn.shape[-1])
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        state = {
            "box": self.region(slots, anchor_init, ray),
            "colour": colour_logit(colour)[:, None],
            "presence": presence.flatten(),
            "shape": (b, n_slots),
        }
        view = {"features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        q = self.sketch_layer(self.queries, slots)
        sketch = self.sketch_head(q, state, frame)
        q = self.refine_layer(q, sketch, state, view)
        refined = self.refine_head(q, state, frame, sketch.geometry.p)
        stages = [stage.unflatten(state["shape"]) for stage in (sketch, refined)]
        return stages, state["box"].unflatten(state["shape"])
