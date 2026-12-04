"""Object decoder: slot -> a box standing on the floor -> P superquadric parts in it (block
level) -> Gaussians starting on their surfaces (point level), as PartGS.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. Parts      a layer and a PartHead -> P superquadrics (centre in the box, half axes,
                rotation, shape exponents; eps = 1 at first: ellipsoids). The
                sketch: from the slot alone (a SketchLayer: learned queries
                modulated by the slot, then self-attention, FFN). The refined
                parts: a RefineLayer (each part reads its own slot's pixels in
                view 0 around itself, then self-attention, FFN); the head moves
                them by a residual on the box coordinates before tanh.
4. Gaussians  SURFACE_SAMPLES points on each part's surface, at fixed angles (q: the
                part's + a sample embedding); a RefineLayer, then an ObjectHead:
                each Gaussian free, moved from its surface point by a residual
                on the box coordinates before tanh (where it starts, no
                gradient: decoupled from the parts); colour from view 0's pixels.

Block level: the parts render as surfels at their surface points, geometry all the part's (aux
losses); overlap: no point inside a part inside another part of its slot. Point level: no Gaussian
inside another part of its slot (enter). Both how deep (-D, linear: a gradient however deep), the
other part's opacity only weighting it (no gradient: turning parts transparent is no way out).
Parsimony (PartGS): mean sqrt(part opacity), as few parts as the image needs; the final Gaussians'
opacity has their part's in it, so the render keeps the parts it needs.

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Part half axes and Gaussian
scale = one view-0 pixel + box mean half size / sqrt(N) x exp(raw) (N of them tile the box).
The earlier stages' parts are rendered as surfels on the same surface points (aux losses).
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
from gsod.utils.geometry import SceneFrame, camera_directions, pixel_size, quat_from_z, quat_rotate, sphere_directions

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Gaussians on each part's surface; their spacing there, on the unit sphere (the side of the area
# each covers, radians).
SURFACE_SAMPLES = 32
SPACING = math.sqrt(4.0 * math.pi / SURFACE_SAMPLES)
HALF_SPACING = SPACING / 2
# Superquadric shape exponents' range (as in the superquadric literature): ~0.1 box, 1 ellipsoid.
EPS_MIN, EPS_MAX = 0.1, 1.9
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


def signed_pow(x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """sign(x) |x|^e, |x| kept off 0 (the gradient of |x|^e, e < 1, is infinite there)."""
    return torch.sign(x) * x.abs().clamp_min(torch.finfo(x.dtype).eps) ** e


def superquadric(part: dict[str, torch.Tensor], angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Superquadrics {"mu", "scale" (half axes), "quat", "eps"} (..., ·) and angles (..., 2), latitude
    eta and longitude omega -> the surface points there, their unit normals (..., 3); scene frame."""
    eta, omega = angles.unbind(-1)
    e1, e2 = part["eps"].unbind(-1)
    a = part["scale"]
    ce, se, cw, sw = torch.cos(eta), torch.sin(eta), torch.cos(omega), torch.sin(omega)
    local = a * torch.stack(
        [signed_pow(ce, e1) * signed_pow(cw, e2), signed_pow(ce, e1) * signed_pow(sw, e2), signed_pow(se, e1)], -1
    )
    normal = torch.stack(
        [
            signed_pow(ce, 2 - e1) * signed_pow(cw, 2 - e2),
            signed_pow(ce, 2 - e1) * signed_pow(sw, 2 - e2),
            signed_pow(se, 2 - e1),
        ],
        -1,
    ) / a
    return part["mu"] + quat_rotate(part["quat"], local), quat_rotate(part["quat"], F.normalize(normal, dim=-1))


def superquadric_distance(points: torch.Tensor, part: dict[str, torch.Tensor]) -> torch.Tensor:
    """Scene-frame points (..., 3), superquadrics (..., ·) -> D = the inside-outside function - 1
    (..., ): < 0 inside, > 0 outside; in log space (its powers reach 2 / EPS_MIN), at most 1 (no
    loss looks further out)."""
    conj = part["quat"] * part["quat"].new_tensor([1.0, -1.0, -1.0, -1.0])
    local = quat_rotate(conj, points - part["mu"]) / part["scale"]
    log = local.abs().clamp_min(torch.finfo(local.dtype).eps).log()
    e1, e2 = part["eps"].unbind(-1)
    xy = torch.logsumexp(2.0 / e2[..., None] * log[..., :2], -1)
    log_psi = torch.logaddexp(e2 / e1 * xy, 2.0 / e1 * log[..., 2])
    return torch.expm1(log_psi.clamp(max=math.log(2.0)))


def parsimony(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Parts (B, K, P, ...) -> PartGS's parsimony (B, K): mean sqrt(opacity) (kept off 0: an absent
    slot's parts have opacity 0, where sqrt's gradient is infinite)."""
    return parts["opacity"].clamp_min(torch.finfo(parts["opacity"].dtype).eps).sqrt().mean(-1)


def box_position(p: torch.Tensor, state: dict) -> torch.Tensor:
    """Box coordinates before tanh (B*K, N, 3) -> centres (B*K, N, 3) in the box."""
    t = torch.tanh(p)  # position in the box, [-1, 1]^3
    xy = state["anchor"][:, None] + state["extent"][:, None, :2] * t[..., :2]
    # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
    lo = BACKGROUND_THICKNESS
    hi = (2.0 * state["extent"][:, 2])[:, None, None]
    return torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)


class PartHead(nn.Module):
    """Part feature -> one superquadric part."""

    def __init__(self, d_model: int, residual: bool = False):
        """residual: the centre starts where the previous stage left it."""
        super().__init__()
        self.mlp = mlp(d_model, d_model, 16)
        with torch.no_grad():
            out = self.mlp[-1]
            if residual:
                out.weight[:3].zero_()
            out.weight[3:].mul_(0.1)
            out.bias.zero_()  # eps = 1 (ellipsoids) at first
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(
        self, feat: torch.Tensor, state: dict, frame: SceneFrame, prev=None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """feat (B*K, P, d), prev: the previous stage's box coordinates before tanh (refine) ->
        parts (B, K, P, ...), their box coordinates p (B*K, P, 3)."""
        raw = self.mlp(feat)
        p = raw[..., 0:3] if prev is None else prev + raw[..., 0:3]
        mu = box_position(p, state)
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*P, 3)
        pixel = pixel_size(flat, frame).reshape(mu.shape[:-1])[..., None]  # size floor: one view-0 pixel
        unit = state["extent"].mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # P parts tile the box

        parts = {
            "mu": mu,
            "scale": pixel + unit * torch.exp(raw[..., 3:6]),  # half axes
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "eps": EPS_MIN + (EPS_MAX - EPS_MIN) * torch.sigmoid(raw[..., 10:12]),
            "opacity": torch.sigmoid(raw[..., 12]) * state["presence"][:, None],
            "rgb": shift_colour(state["colour"][:, None], raw[..., 13:16]),  # slot colour + a residual
        }
        return {name: value.unflatten(0, state["shape"]) for name, value in parts.items()}, p


class ObjectHead(nn.Module):
    """Gaussian feature -> one free Gaussian (the point level): moved from where it starts by a
    residual on the box coordinates before tanh; colour from view 0's pixel under it; opacity its own
    x its part's (PartGS: a block's Gaussians share its opacity), so the render keeps the parts it
    needs opaque."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 23)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight[:3].zero_()  # where it starts, at first
            out.weight[3:].mul_(0.1)
            out.weight[14:].zero_()  # view-independent at first
            out.bias.zero_()
            out.bias[6] = 1.0  # identity quaternion (wxyz)

    def forward(
        self,
        feat: torch.Tensor,
        p: torch.Tensor,
        part_opacity: torch.Tensor,
        state: dict,
        frame: SceneFrame,
        image: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """feat (B*K, N, d), where the Gaussians start: p (B*K, N, 3), box coordinates before tanh;
        their parts' opacity (B*K, N; the slot's presence in it); view 0 (B, 3, H, W) -> Gaussians
        (B, K, N, ...)."""
        raw = self.mlp(feat)
        mu = box_position(p + raw[..., 0:3], state)
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*N, 3)
        pixel = pixel_size(flat, frame).reshape(mu.shape[:-1])[..., None]  # scale floor: one view-0 pixel
        unit = state["extent"].mean(-1)[:, None, None] / math.sqrt(mu.shape[1])  # N Gaussians tile the box

        gaussians = {
            "mu": mu,
            "scale": pixel + unit * torch.exp(raw[..., 3:6]),
            "quat": F.normalize(raw[..., 6:10], dim=-1),
            "opacity": torch.sigmoid(raw[..., 10]) * part_opacity,
            "rgb": shift_colour(pixel_colours(flat, image, frame).reshape(mu.shape), raw[..., 11:14]),
            "sh1": raw[..., 14:23].unflatten(-1, (3, 3)),
        }
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}


def box_coordinates(mu: torch.Tensor, state: dict) -> torch.Tensor:
    """Centres (B*K, N, 3) -> their box coordinates before tanh (box_position's inverse),
    kept just inside the box."""
    t_xy = (mu[..., :2] - state["anchor"][:, None]) / state["extent"][:, None, :2]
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
        parts_per_slot: int,
        hidden_dim: int,
        image_size: tuple[int, int],
    ):
        super().__init__()
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        self.queries = nn.Parameter(torch.randn(int(parts_per_slot), d) * QUERY_STD)
        self.region = RegionHead(z_dim)
        self.sketch_layer, self.sketch_head = SketchLayer(z_dim, d), PartHead(d)
        self.part_layer, self.part_head = RefineLayer(z_dim, d, image_size), PartHead(d, residual=True)
        self.sample_embed = nn.Parameter(torch.randn(SURFACE_SAMPLES, d) * 0.1)
        # The surface points' angles (latitude, longitude): directions spread over the sphere.
        dirs = sphere_directions(SURFACE_SAMPLES)
        angles = torch.stack([torch.asin(dirs[:, 2].clamp(-1.0, 1.0)), torch.atan2(dirs[:, 1], dirs[:, 0])], -1)
        self.register_buffer("angles", angles, persistent=False)
        self.gaussian_layer = RefineLayer(z_dim, d, image_size)
        self.gaussian_head = ObjectHead(d)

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
        SceneFrames, image and pixel features (B, C', H, W) -> each stage's Gaussians (B, K, N, ...):
        [the sketch's parts, the refined parts (both as surfels), the final Gaussians]; the box and the
        block / point level penalties {"overlap", "enter", "parsimony" (B, K)}, the refined parts' "eps"
        (B, K, P, 2) {"anchor_init" (B, K, 3),
        "anchor" (B, K, 2), "extent" (B, K, 3), "presence" (B, K)}; scene frame."""
        b, n_slots = slots.shape[:2]
        side = math.isqrt(attn.shape[-1])
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        box = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        anchor, extent = self.region(slots, anchor_init, ray)
        state = {
            "anchor": anchor,
            "extent": extent,
            "colour": colour,
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        box["presence"] = state["presence"].unflatten(0, (b, n_slots))
        view = {"image": image, "features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        q = self.sketch_layer(self.queries, slots)
        sketch, p = self.sketch_head(q, state, frame)
        q = self.part_layer(q, p, sketch, state, view)
        parts, p = self.part_head(q, state, frame, p)
        q, p, at = self.surface_samples(q, parts, state)
        q = self.gaussian_layer(q, p, at, state, view)
        part_opacity = parts["opacity"].flatten(0, 1).repeat_interleave(SURFACE_SAMPLES, 1)  # with its gradient
        gaussians = self.gaussian_head(q, p, part_opacity, state, frame, image)
        box["overlap"] = self.overlap(sketch, state) + self.overlap(parts, state)
        box["enter"] = self.enter(gaussians, parts, state)
        box["parsimony"] = parsimony(sketch) + parsimony(parts)
        box["eps"] = parts["eps"]
        return [self.surfels(sketch, state, frame), self.surfels(parts, state, frame), gaussians], box

    def on_surface(self, parts: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Parts (B, K, P, ...) -> each surface point's part (B*K, P*S, ...) and angles on it
        (B*K, P*S, 2); point j of part i at i*S + j, S = SURFACE_SAMPLES."""
        part = {name: value.flatten(0, 1).repeat_interleave(SURFACE_SAMPLES, 1) for name, value in parts.items()}
        angles = self.angles.repeat(parts["mu"].shape[2], 1).expand(part["mu"].shape[0], -1, -1)
        return part, angles

    def surface_samples(
        self, q: torch.Tensor, parts: dict[str, torch.Tensor], state: dict
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Parts' q (B*K, P, d), parts (B, K, P, ...) -> the Gaussians' q, where they start p
        (B*K, P*S, ...), box coordinates before tanh, and where they first read {"mu", "scale",
        "quat"} (B, K, P*S, ...): the surface points. No gradient to the parts (PartGS's point level:
        the Gaussians decoupled; the block level trains them)."""
        q = (q[:, :, None] + self.sample_embed).flatten(1, 2)
        part, angles = self.on_surface({name: value.detach() for name, value in parts.items()})
        mu, _ = superquadric(part, angles)
        at = {
            "mu": mu,
            "scale": part["scale"] / math.sqrt(SURFACE_SAMPLES),  # S points share the part's surface
            "quat": part["quat"],
        }
        p = box_coordinates(mu, state).detach()
        return q, p, {name: value.unflatten(0, state["shape"]) for name, value in at.items()}

    @staticmethod
    def inside_others(points: torch.Tensor, parts: dict[str, torch.Tensor], state: dict) -> torch.Tensor:
        """Points of each part (B*K, P*S, 3; point j of part i at i*S + j), parts (B, K, P, ...) -> how
        deep each is inside the other parts of its slot (-D, 0 outside), weighted by their opacity
        (no gradient), summed, mean (B, K)."""
        n, n_parts = points.shape[1], parts["mu"].shape[2]
        part = {name: value.flatten(0, 1)[:, None].expand(-1, n, *value.shape[2:]) for name, value in parts.items()}
        d = superquadric_distance(points[:, :, None].expand_as(part["mu"]), part)  # (B*K, N, P)
        own = torch.arange(n, device=d.device)[:, None] // SURFACE_SAMPLES
        other = own != torch.arange(n_parts, device=d.device)  # (N, P)
        inside = F.relu(-d) * part["opacity"].detach() * other
        return inside.sum(-1).mean(-1).unflatten(0, state["shape"])

    def overlap(self, parts: dict[str, torch.Tensor], state: dict) -> torch.Tensor:
        """Parts (B, K, P, ...) -> the block level's overlap (B, K): points inside each part (its surface
        points pulled towards its centre by a random cube-root fraction: about uniform in the volume,
        no gradient) inside the others."""
        part, angles = self.on_surface(parts)
        surface, _ = superquadric(part, angles)
        r = torch.rand_like(surface[..., :1]) ** (1.0 / 3.0)
        points = (part["mu"] + r * (surface - part["mu"])).detach()
        return self.inside_others(points, parts, state)

    def enter(self, gaussians: dict[str, torch.Tensor], parts: dict[str, torch.Tensor], state: dict) -> torch.Tensor:
        """Final Gaussians (B, K, P*S, ...), parts (B, K, P, ...) -> the point level's enter (B, K): the
        Gaussians inside the other parts of their slot."""
        return self.inside_others(gaussians["mu"].flatten(0, 1), parts, state)

    def surfels(self, parts: dict[str, torch.Tensor], state: dict, frame: SceneFrame) -> dict[str, torch.Tensor]:
        """Parts (B, K, P, ...) -> flat Gaussians (B, K, P*S, ...) at their surface points, facing
        along the normal: as wide as the spacing there, one view-0 pixel thick; the part's opacity
        and colour (renders the parts' shapes for the aux losses)."""
        part, angles = self.on_surface(parts)
        mu, normal = superquadric(part, angles)
        flat = mu.unflatten(0, (state["shape"][0], -1)).flatten(1, 2)  # (B, K*P*S, 3)
        thick = pixel_size(flat, frame).reshape(mu.shape[:-1])
        wide = HALF_SPACING * part["scale"].mean(-1)
        surfels = {
            "mu": mu,
            "scale": torch.stack([wide, wide, thick], -1),
            "quat": quat_from_z(normal),
            "opacity": part["opacity"],
            "rgb": part["rgb"],
            "sh1": mu.new_zeros(*mu.shape[:-1], 3, 3),
        }
        return {name: value.unflatten(0, state["shape"]) for name, value in surfels.items()}
