"""Object decoder: slot -> a box standing on the floor -> patches in it -> Gaussians on them.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. patches      each slot's P surface patches (AtlasNet's): a shared MLP (PatchHead) takes a patch
                token and a point (u, v) of the patch to box coordinates p before tanh, inside the
                box. They start on the sides and the top of a box within it (p = +-1).
4. Gaussians    2DGS discs at an n x n grid of (u, v) on each patch: their centres the surface's
                points; their axes along the grid, one spacing each (grid_gaussians): the geometry
                is the patches' alone. Their opacity, colour and SH: an MLP (AppearanceHead) of each
                Gaussian's own feature.
5. Stages       the sketch: patch tokens from the slot alone (learned queries modulated by it).
                The parents: a RefineLayer (each patch's points read their own slot's pixels in
                view 0 around them, averaged into its token; then self-attention among the patches,
                FFN); the patches' shape refined by a residual on p, each Gaussian's appearance from
                its own read. The split: the same surface on a grid SPLIT times as dense. The
                children: refined again; colour from view 0's pixels.

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Gaussian scale: one grid
spacing (in-plane) and one view-0 pixel (across; the renderer ignores it, the lifter reads within it).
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
from gsod.utils.geometry import SceneFrame, camera_directions, pixel_size, quat_from_matrix

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Children per parent in the split: points per coarse grid cell (a square).
SPLIT = 4
# Each patch's grid of Gaussians: PATCH_GRID x PATCH_GRID (u, v) points (the parents').
PATCH_GRID = 4
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Spread of the learned patch queries.
QUERY_STD = 2.0
# Transformer heads; RegionHead MLP width.
N_HEADS = 4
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


def uv_grid(n: int, device: torch.device) -> torch.Tensor:
    """(n * n, 2) points (u, v) at the cell centres of an n x n grid on [0, 1]^2, u-major."""
    c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    u, v = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([u, v], -1).reshape(-1, 2)


def patch_faces() -> torch.Tensor:
    """Where the N_PATCHES patches start (N_PATCHES, 3, 3): each one's origin and its u, v spans,
    box coordinates before tanh; point (u, v) at origin + u span_u + v span_v. The box p in
    [-1, 1]^3: its 4 sides whole, its top in 2 x 2; not its bottom (on the floor, never seen)."""
    x, y, z = torch.eye(3)
    sides = [(s * x - y - z, 2 * y, 2 * z) for s in (-1, 1)] + [(s * y - x - z, 2 * x, 2 * z) for s in (-1, 1)]
    top = [(z + (a - 1) * x + (b - 1) * y, x, y) for a in (0, 1) for b in (0, 1)]
    return torch.stack([torch.stack(face) for face in sides + top])


def box_position(p: torch.Tensor, state: dict) -> torch.Tensor:
    """Box coordinates before tanh (B*K, N, 3) -> centres (B*K, N, 3), inside the box."""
    t = torch.tanh(p)  # position in the box, [-1, 1]^3
    xy = state["anchor"][:, None] + state["extent"][:, None, :2] * t[..., :2]
    # Height: the box's [0, 2 ez], kept above the floor's Gaussians.
    lo = BACKGROUND_THICKNESS
    hi = (2.0 * state["extent"][:, 2])[:, None, None]
    return torch.cat([xy, lo + (hi - lo) * 0.5 * (t[..., 2:] + 1.0)], -1)


def _length(x: torch.Tensor) -> torch.Tensor:
    """|x| over the last dim, kept; its gradient finite at 0."""
    return (x.square().sum(-1, keepdim=True) + 1e-12).sqrt()


def grid_gaussians(mu: torch.Tensor, axes: torch.Tensor, pixel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch grid points (B*K, P, n, n, 3) (u, v), each patch's start directions of u, v (P, 2, 3),
    one view-0 pixel at each point (B*K, P, n, n, 1) -> a disc's "scale" (.., 3) and "quat" (.., 4) at
    each point: in-plane axes along the grid, one spacing each (central differences, one-sided at
    the edges); the third, across it, one pixel. The tangents get a pixel along the start directions,
    so the frame never degenerates."""
    t_u, t_v = torch.gradient(mu, dim=(-4, -3))
    t_u = t_u + pixel * axes[:, None, None, 0]
    t_v = t_v + pixel * axes[:, None, None, 1]
    len_u, len_v = _length(t_u), _length(t_v)
    e_u = t_u / len_u
    normal = torch.cross(t_u, t_v, dim=-1)
    normal = normal / _length(normal)
    rot = torch.stack([e_u, torch.cross(normal, e_u, dim=-1), normal], -1)  # columns: the disc's axes
    return torch.cat([len_u, len_v, pixel], -1), quat_from_matrix(rot)


class PatchHead(nn.Module):
    """Geometry: a patch token and points (u, v) of the patch -> where they are, box coordinates
    before tanh (to add to the previous stage's, or to the patch's start; zero at first)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model + 2, d_model, 3)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(self, token: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        """token (B*K, P, d), uv (M, 2) -> (B*K, P, M, 3)."""
        lead = (*token.shape[:2], uv.shape[0])
        return self.mlp(torch.cat([token[:, :, None].expand(*lead, -1), uv.expand(*lead, -1)], -1))


class AppearanceHead(nn.Module):
    """Appearance: a Gaussian's feature -> its opacity, colour (a base + a residual) and SH."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = mlp(d_model, d_model, 13)
        with torch.no_grad():
            out = self.mlp[-1]
            out.weight.mul_(0.1)
            out.weight[4:].zero_()  # view-independent at first
            out.bias.zero_()

    def forward(self, h: torch.Tensor, base: torch.Tensor, presence: torch.Tensor) -> dict[str, torch.Tensor]:
        """h (B*K, G, d), base colours (B*K, G or 1, 3), presence (B*K,) -> "opacity", "rgb", "sh1"."""
        raw = self.mlp(h)
        return {
            "opacity": torch.sigmoid(raw[..., 0]) * presence[:, None],
            "rgb": shift_colour(base, raw[..., 1:4]),
            "sh1": raw[..., 4:13].unflatten(-1, (3, 3)),
        }


class TransformerLayer(nn.Module):
    """Self-attention among a slot's patches (pos, if given, added to its queries and keys:
    DAB-DETR's positional queries), FFN; pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = mlp(d_model, 2 * d_model, d_model, act=nn.GELU)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """x (K, P, d), pos (K, P, d) -> (K, P, d)."""
        h = self.norm_self(x)
        qk = h if pos is None else h + pos
        x = x + self.self_attn(qk, qk, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class SketchLayer(nn.Module):
    """The learned patch queries, modulated by the slot (adaLN, the slot's only way in: shift and
    scale of the queries' norm, zero at first) -> the patch tokens."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Linear(z_dim, 2 * d)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, queries: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """Learned queries (P, d), slots (K, C) -> (K, P, d)."""
        shift, scale = self.modulation(slot)[:, None].chunk(2, -1)
        return self.norm(queries) * (1 + scale) + shift


class RefineLayer(nn.Module):
    """Patch tokens + what their points read of their own slot in view 0 (PixelLifter, averaged over
    the patch) -> a TransformerLayer whose self-attention knows where each patch is (its points' mean
    box coordinates, its size against the box); and each point's read, for its appearance."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # mean tanh(p) (3), log((std + pixel) / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(
        self, token: torch.Tensor, h: torch.Tensor, p: torch.Tensor, gaussians: dict, state: dict, view: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Patch tokens (B*K, P, d); their points' features h (B*K, P, M, d), box coordinates before
        tanh p (B*K, P, M, 3), and Gaussians "mu", "scale", "quat" (B, K, P*M, ...); view 0's
        {"image", "features", "attn", "frame"} -> tokens (B*K, P, d), each point's read (B*K, P, M, d)."""
        n_patches, m = p.shape[1:3]
        read = self.lifter(h.flatten(1, 2), gaussians, **view).unflatten(1, (n_patches, m))
        mu = gaussians["mu"].flatten(0, 1).unflatten(1, (n_patches, m)).detach()
        pixel = gaussians["scale"].flatten(0, 1)[..., 2].unflatten(1, (n_patches, m)).mean(2, keepdim=True)
        size = ((mu.std(2) + pixel.detach()) / state["extent"][:, None]).log()
        pos = self.pos_embed(torch.cat([torch.tanh(p.detach()).mean(2), size], -1))
        return self.layer(token + read.mean(2), pos), read


class ObjectDecoder(nn.Module):
    """Object slots -> patches -> Gaussians on them, scene frame."""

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
        n_patches = int(gaussians_per_slot) // PATCH_GRID**2
        assert n_patches * PATCH_GRID**2 == gaussians_per_slot, "gaussians_per_slot: patches x PATCH_GRID^2"
        faces = patch_faces()
        assert n_patches == faces.shape[0], f"the patch layout is for {faces.shape[0]} patches"
        self.register_buffer("faces", faces, persistent=False)
        self.register_buffer("axes", F.normalize(faces[:, 1:], dim=-1), persistent=False)
        self.queries = nn.Parameter(torch.randn(n_patches, d) * QUERY_STD)
        self.uv_embed = nn.Linear(2, d)
        self.region = RegionHead(z_dim)
        self.sketch_layer = SketchLayer(z_dim, d)
        self.sketch_shape, self.sketch_look = PatchHead(d), AppearanceHead(d)
        self.parent_layer = RefineLayer(z_dim, d, image_size)
        self.parent_shape, self.parent_look = PatchHead(d), AppearanceHead(d)
        self.child_layer = RefineLayer(z_dim, d, image_size)
        self.child_shape, self.child_look = PatchHead(d), AppearanceHead(d)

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
        SceneFrames, image and pixel features (B, C', H, W) -> each stage's Gaussians (B, K, G, ...):
        [the sketch, the parents, the children (the final ones)]; the box {"anchor_init" (B, K, 3),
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
        coarse = uv_grid(PATCH_GRID, slots.device)
        fine = uv_grid(PATCH_GRID * math.isqrt(SPLIT), slots.device)  # SPLIT points per coarse cell

        # The sketch: patches from the slot alone.
        t0 = self.sketch_layer(self.queries, slots)  # (B*K, P, d)

        def sketch_surface(uv: torch.Tensor) -> torch.Tensor:  # the sketch's p at any (u, v)
            return self.start(uv) + self.sketch_shape(t0, uv)

        p = sketch_surface(coarse)
        h = t0[:, :, None] + self.uv_embed(coarse)
        sketch = self.geometry(p, state, frame)
        sketch.update(self.appearance(self.sketch_look, h, sketch, state, frame))

        # The parents: the patches' shape refined, reading view 0; their Gaussians' appearance.
        t1, read = self.parent_layer(t0, h, p, sketch, state, view)
        p = p + self.parent_shape(t1, coarse)
        parents = self.geometry(p, state, frame)
        h = t1[:, :, None] + self.uv_embed(coarse) + read
        parents.update(self.appearance(self.parent_look, h, parents, state, frame))

        # The split: the same surface on the fine grid; the children: refined again.
        p = sketch_surface(fine) + self.parent_shape(t1, fine)
        at = self.geometry(p, state, frame)
        h = t1[:, :, None] + self.uv_embed(fine)
        t2, read = self.child_layer(t1, h, p, at, state, view)
        p = p + self.child_shape(t2, fine)
        children = self.geometry(p, state, frame)
        h = t2[:, :, None] + self.uv_embed(fine) + read
        children.update(self.appearance(self.child_look, h, children, state, frame, image))
        return [sketch, parents, children], box

    def start(self, uv: torch.Tensor) -> torch.Tensor:
        """uv (M, 2) -> the patches' points on the start box (P, M, 3), box coordinates before tanh."""
        f = self.faces[:, None]  # (P, 1, 3, 3)
        return f[..., 0, :] + uv[:, :1] * f[..., 1, :] + uv[:, 1:] * f[..., 2, :]

    def geometry(self, p: torch.Tensor, state: dict, frame: SceneFrame) -> dict[str, torch.Tensor]:
        """Box coordinates before tanh of the patches' n x n grid points (B*K, P, n*n, 3) -> their
        "mu", "scale", "quat" (B, K, P*n*n, ...), discs on the surface."""
        bk, n_patches, m = p.shape[:3]
        n = math.isqrt(m)
        mu = box_position(p.flatten(1, 2), state)  # (B*K, G, 3)
        pixel = pixel_size(mu.unflatten(0, state["shape"]).flatten(1, 2), frame).view(bk, n_patches, n, n, 1)
        scale, quat = grid_gaussians(mu.view(bk, n_patches, n, n, 3), self.axes, pixel)
        gaussians = {"mu": mu, "scale": scale.flatten(1, 3), "quat": quat.flatten(1, 3)}
        return {name: value.unflatten(0, state["shape"]) for name, value in gaussians.items()}

    @staticmethod
    def appearance(
        head: AppearanceHead,
        h: torch.Tensor,
        gaussians: dict,
        state: dict,
        frame: SceneFrame,
        image: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Features h (B*K, P, M, d) of the Gaussians (B, K, P*M, ...) -> their "opacity", "rgb",
        "sh1" (B, K, P*M, ...); base colour the slot's, or with image view 0's pixel under each."""
        if image is None:
            base = state["colour"][:, None]
        else:
            mu = gaussians["mu"].flatten(1, 2)  # (B, K*G, 3)
            base = pixel_colours(mu, image, frame).reshape(-1, gaussians["mu"].shape[2], 3)
        look = head(h.flatten(1, 2), base, state["presence"])
        return {name: value.unflatten(0, state["shape"]) for name, value in look.items()}
