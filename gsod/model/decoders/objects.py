"""Object decoder: slot -> a box standing on the floor -> a closed surface in it -> Gaussians on it.

1. anchor_init  each view-0 token's ray (pixel back-projected with the
                camera) meets the floor z = 0; their attention-weighted mean
                = anchor_init, the starting point on the floor.
2. box          RegionHead: anchor = anchor_init + learned shift along /
                across the ray (on the floor); half sizes (ex, ey, ez). The
                box spans x, y: anchor +- (ex, ey), z: [0, 2 ez], so its
                centre is at height ez.
3. surface      a sphere deformed inside the box (Unicorn's template): an icosphere's vertices in box
                coordinates p before tanh, the unit sphere at first. Closed, and opaque until the
                points stage (opacity = presence): it fills its silhouette in every view, no billboard.
4. Gaussians    one per face (Mesh.frames): at its centre, its axes the face's (an edge, the normal),
                its size sigma the face's (a pixel + half its mean edge) times exp(log-scales of its
                appearance): not flat. The same faces in every stage: no split.
5. Stages       SketchLayer -> SurfaceLayer -> PointLayer, each one a geometry decoder and an
                appearance decoder (the Gaussians' log-scales, colour, SH; residuals on the previous
                stage's), all MLPs.
                The sketch, from the slot alone: ShapeField (Unicorn's deformation field: slot and
                sphere direction -> a 3D offset); one token per face (slot + its direction), colour the
                slot's + a residual, no SH.
                The surface (surface-level refine), reading view 0: vertex tokens (PixelLifter around
                each vertex, self-attention among them, FFN); each vertex moves along its normal, at
                most its edge length; each face's appearance from its vertices' tokens.
                The points (point-level refine), reading view 0 again around the new surface: face
                tokens (PixelLifter, self-attention among them, FFN); each Gaussian off its face by at
                most REACH sigma (two in-plane, one along the normal) and turned, its opacity learned
                (holes), colour from view 0's pixel under it. Only they may leave the surface.

Each stage its own parameters and its own render (DETR's decoder layers and aux losses).

Box sizes and shifts unbounded; BOX_INIT only sets where they start. Opacity x presence (attention
area / AREA_FULL, at most 1, no gradient): the attention decides whether a slot shows.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import mlp, shift_colour
from gsod.model.decoders.lifter import PixelLifter, pixel_colours
from gsod.utils.geometry import (
    SceneFrame,
    camera_directions,
    icosphere,
    mesh_edges,
    pixel_size,
    quat_from_matrix,
    quat_mul,
    quat_rotate,
)

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Every stage's icosphere: 162 vertices, 320 faces (Gaussians). Simple objects: Unicorn's level 3
# (642 / 1280) would be more than needed.
MESH_LEVEL = 2
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Transformer heads; RegionHead MLP width.
N_HEADS = 4
REGION_HIDDEN = 64
# A face's appearance (LookHead): log-scales (3), colour residual (3), SH degree 1 (9); the points'
# opacity after them.
LOOK = 15
SH1 = slice(6, 15)
# How far a point-level Gaussian may leave its face, units of its sigma, along the face's axes: in-plane
# (about an edge: to its neighbours, to gather on thin parts), along the normal (staying on the surface).
REACH = (2.0, 2.0, 1.0)
# The identity rotation, wxyz.
IDENTITY = (1.0, 0.0, 0.0, 0.0)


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


def zero_last(net: nn.Sequential) -> nn.Sequential:
    """net, its last layer zero: its output 0 at first."""
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.zero_()
    return net


class Mesh(nn.Module):
    """A closed triangle mesh (genus 0) of fixed connectivity, its vertices given by their
    directions on the unit sphere (its template): buffers only."""

    def __init__(self, dirs: torch.Tensor, faces: torch.Tensor):
        super().__init__()
        edges = mesh_edges(faces)
        assert dirs.shape[0] - edges.shape[0] + faces.shape[0] == 2, "not a closed genus-0 mesh"
        degree = torch.zeros(dirs.shape[0]).index_add(0, edges.flatten(), torch.ones(edges.numel()))
        x = dirs[faces]
        self.register_buffer("dirs", dirs, persistent=False)  # (V, 3)
        self.register_buffer("faces", faces, persistent=False)  # (F, 3)
        self.register_buffer("edges", edges, persistent=False)  # (E, 2)
        self.register_buffer("degree", degree[:, None], persistent=False)  # (V, 1)
        self.register_buffer("face_dirs", F.normalize(x.mean(1), dim=-1), persistent=False)  # (F, 3)
        self.register_buffer("face_edge", F.normalize(x[:, 1] - x[:, 0], dim=-1), persistent=False)  # (F, 3)

    def vertex_normals(self, x: torch.Tensor) -> torch.Tensor:
        """Vertices (B*K, V, 3) -> unit normals (B*K, V, 3), their faces' area-weighted."""
        corners = x[:, self.faces]
        cross = torch.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0], dim=-1)
        summed = torch.zeros_like(x).index_add(1, self.faces.flatten(), cross.repeat_interleave(3, 1))
        return summed / _length(summed)

    def spacing(self, x: torch.Tensor) -> torch.Tensor:
        """Vertices (B*K, V, 3) -> the mean length of the edges at each (B*K, V, 1)."""
        length = _length(x[:, self.edges[:, 0]] - x[:, self.edges[:, 1]])  # (B*K, E, 1)
        total = torch.zeros_like(x[..., :1]).index_add(1, self.edges.flatten(), length.repeat_interleave(2, 1))
        return total / self.degree

    def frames(self, verts: torch.Tensor, pixel: torch.Tensor) -> dict[str, torch.Tensor]:
        """Scene-frame vertices (B*K, V, 3), one view-0 pixel at each face's centre (B*K, F, 1) -> per
        face (B*K, F, ...): "mu" its centre, "quat" its axes (its first edge, the normal last),
        "sigma" (.., 1) a pixel + half its mean edge. A pixel along the template's normal and edge
        keeps the axes finite when a face degenerates."""
        x = verts[:, self.faces]  # (B*K, F, 3, 3)
        e01, e12, e20 = x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 1], x[:, :, 0] - x[:, :, 2]
        normal = torch.cross(e01, -e20, dim=-1) + pixel * self.face_dirs
        normal = normal / _length(normal)
        tangent = e01 + pixel * self.face_edge
        tangent = tangent - (tangent * normal).sum(-1, keepdim=True) * normal
        tangent = tangent / _length(tangent)
        rot = torch.stack([tangent, torch.cross(normal, tangent, dim=-1), normal], -1)  # columns: the axes
        mean_edge = (_length(e01) + _length(e12) + _length(e20)) / 3.0
        return {"mu": x.mean(2), "quat": quat_from_matrix(rot), "sigma": pixel + 0.5 * mean_edge}


class ShapeField(nn.Module):
    """The sketch's geometry (Unicorn's deformation field): the slot and sphere directions -> 3D
    offsets in box coordinates before tanh, zero at first (the sphere). Directions in raw, no Fourier
    features: a smooth surface."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.from_dir = nn.Linear(3, d)
        self.from_slot = nn.Linear(z_dim, d)
        self.mlp = zero_last(mlp(d, d, 3))

    def forward(self, slots: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        """slots (B*K, C), dirs (V, 3) -> (B*K, V, 3)."""
        return self.mlp(torch.relu(self.from_dir(dirs) + self.from_slot(slots)[:, None]))


class TransformerLayer(nn.Module):
    """Self-attention among a slot's tokens (pos, if given, added to its queries and keys: DAB-DETR's
    positional queries), FFN; pre-norm."""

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


# Each stage's output, a plain dict (B*K, ...): "p" the vertices in box coordinates before tanh and
# "verts" in the scene (V, 3); "at" each face's frame ("mu", "quat", "sigma"); "look" each face's
# appearance (F, LOOK); tokens "vertex" (V, d) and "face" (F, d); "gaussians" one per face.


def batched(g: dict, state: dict) -> dict:
    """(B*K, ...) -> (B, K, ...)."""
    return {name: x.unflatten(0, state["shape"]) for name, x in g.items()}


def place(p: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> tuple[torch.Tensor, dict]:
    """Vertices in box coordinates before tanh (B*K, V, 3) -> in the scene (B*K, V, 3), inside the
    box; their faces' Mesh.frames."""
    verts = box_position(p, state)
    centre = verts[:, mesh.faces].mean(2)
    pixel = pixel_size(centre.unflatten(0, state["shape"]).flatten(1, 2), frame).view_as(centre[..., :1])
    return verts, mesh.frames(verts, pixel)


def dress(at: dict, look: torch.Tensor, base: torch.Tensor, state: dict) -> dict[str, torch.Tensor]:
    """Faces' "mu", "quat", "sigma" (B*K, F, ...), their appearance (B*K, F, LOOK), base colours
    (B*K, F or 1, 3) -> Gaussians (B*K, F, ...), opacity the slot's presence."""
    return {
        "mu": at["mu"],
        "scale": at["sigma"] * look[..., :3].exp(),
        "quat": at["quat"],
        "opacity": state["presence"][:, None].expand(look.shape[:2]),
        "rgb": shift_colour(base, look[..., 3:6]),
        "sh1": look[..., SH1].unflatten(-1, (3, 3)),
    }


class SketchLayer(nn.Module):
    """The sketch, from the slot alone. Geometry: ShapeField. Appearance: a token per face (slot + its
    direction) -> log-scales and a colour residual on the slot's colour (no SH). Also each vertex's
    token (slot + its direction), for the surface layer."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.slot_embed = nn.Linear(z_dim, d)
        self.dir_embed = mlp(3, d, d)
        self.shape = ShapeField(z_dim, d)
        self.look = zero_last(mlp(d, d, 6))  # log-scales, colour; no SH

    def forward(self, slots: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> dict:
        """Object slots (B*K, C) -> the stage (see above)."""
        z = self.slot_embed(slots)[:, None]  # (B*K, 1, d)
        p = mesh.dirs + self.shape(slots, mesh.dirs)
        verts, at = place(p, mesh, state, frame)
        face = z + self.dir_embed(mesh.face_dirs)
        look = F.pad(self.look(face), (0, LOOK - 6))  # SH 0
        return {
            "p": p,
            "verts": verts,
            "at": at,
            "look": look,
            "vertex": z + self.dir_embed(mesh.dirs),
            "face": face,
            "gaussians": dress(at, look, state["colour"], state),
        }


class SurfaceLayer(nn.Module):
    """Surface-level refine: the vertex tokens + what each reads of its own slot in view 0 (PixelLifter
    around the vertex, within half its edges) -> a TransformerLayer among the vertices (its
    self-attention knowing where each is: tanh(p), its edges against the box). Geometry: each vertex
    moves along its normal, at most its edge length (the surface stays closed). Appearance: each face's
    token (+ its vertices' mean) -> a residual on the previous look."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log((mean edge + pixel) / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)
        self.shape = zero_last(mlp(d, d, 1))
        self.look = zero_last(mlp(d, d, LOOK))

    def forward(self, prev: dict, mesh: Mesh, state: dict, view: dict) -> dict:
        """The previous stage; view 0's {"image", "features", "attn", "frame"} -> this stage."""
        verts = prev["verts"].detach()
        pixel = pixel_size(verts.unflatten(0, state["shape"]).flatten(1, 2), view["frame"]).view_as(verts[..., :1])
        spacing = mesh.spacing(verts)
        around = {
            "mu": verts,
            "scale": (0.5 * spacing + pixel).expand_as(verts),
            "quat": verts.new_tensor(IDENTITY).expand(*verts.shape[:-1], 4),
        }
        surface = batched(prev["gaussians"], state)  # the previous closed surface hides its far side
        read = self.lifter(prev["vertex"], batched(around, state), surface, **view)
        size = ((spacing + pixel) / state["extent"][:, None]).log()
        q = self.layer(prev["vertex"] + read, self.pos_embed(torch.cat([torch.tanh(prev["p"].detach()), size], -1)))

        p = prev["p"].detach()
        p = prev["p"] + torch.tanh(self.shape(q)) * mesh.spacing(p) * mesh.vertex_normals(p)
        verts, at = place(p, mesh, state, view["frame"])
        face = prev["face"] + q[:, mesh.faces].mean(2)
        look = prev["look"] + self.look(face)
        return {
            "p": p,
            "verts": verts,
            "at": at,
            "look": look,
            "vertex": q,
            "face": face,
            "gaussians": dress(at, look, state["colour"], state),
        }


class PointLayer(nn.Module):
    """Point-level refine: the face tokens + what each reads of its own slot in view 0 around its
    Gaussian (PixelLifter) -> a TransformerLayer among the faces (its self-attention knowing where each
    is: tanh(p) of its centre, its sigma against the box), so the Gaussians can share out the detail.
    Geometry: each Gaussian off its face by at most REACH sigma (the face's axes) and turned.
    Appearance: residuals on the previous look, colour from view 0's pixel under it, its opacity
    learned (holes)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) of the face's centre (3), log(sigma / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)
        self.shape = zero_last(mlp(d, d, 7))  # offset (3, units of sigma, the face's axes), rotation residual (4)
        self.look = zero_last(mlp(d, d, LOOK + 1))  # and the opacity
        self.register_buffer("reach", torch.tensor(REACH), persistent=False)

    def forward(self, prev: dict, mesh: Mesh, state: dict, view: dict) -> tuple[dict, torch.Tensor]:
        """The previous stage; view 0 -> the final Gaussians (B*K, F, ...), each one's offset along its
        face's normal (B*K, F), units of sigma."""
        at = prev["at"]
        surface = batched(prev["gaussians"], state)
        read = self.lifter(prev["face"], surface, surface, **view)  # the surface's Gaussians, hidden by its far side
        centre = torch.tanh(prev["p"].detach()[:, mesh.faces].mean(2))
        size = (at["sigma"].detach() / state["extent"][:, None]).log()
        t = self.layer(prev["face"] + read, self.pos_embed(torch.cat([centre, size], -1)))
        point, look = self.shape(t), self.look(t)
        offset = self.reach * torch.tanh(point[..., :3])
        mu = at["mu"] + quat_rotate(at["quat"], at["sigma"] * offset)
        turn = F.normalize(point[..., 3:] + point.new_tensor(IDENTITY), dim=-1)
        moved = {"mu": mu, "quat": quat_mul(at["quat"], turn), "sigma": at["sigma"]}
        base = pixel_colours(mu.unflatten(0, state["shape"]).flatten(1, 2), view["image"], view["frame"])
        inherited = prev["look"]
        inherited = torch.cat([inherited[..., :3], torch.zeros_like(inherited[..., 3:6]), inherited[..., 6:]], -1)
        gaussians = dress(moved, inherited + look[..., :LOOK], base.reshape(mu.shape), state)
        gaussians["opacity"] = torch.sigmoid(look[..., LOOK]) * state["presence"][:, None]
        return gaussians, offset[..., 2]


class ObjectDecoder(nn.Module):
    """Object slots -> a closed surface in a box -> Gaussians on it, scene frame: the box, then
    SketchLayer -> SurfaceLayer -> PointLayer on one mesh."""

    def __init__(
        self,
        z_dim: int,
        gaussians_per_slot: int,
        hidden_dim: int,
        image_size: tuple[int, int],
    ):
        """gaussians_per_slot: unused, the mesh sets the count (kept for older runs' configs)."""
        super().__init__()
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        self.mesh = Mesh(*icosphere(MESH_LEVEL))
        self.region = RegionHead(z_dim)
        self.sketch_layer = SketchLayer(z_dim, d)
        self.surface_layer = SurfaceLayer(z_dim, d, image_size)
        self.point_layer = PointLayer(z_dim, d, image_size)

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
        [the sketch, the surface, the points (the final ones)]; the box {"anchor_init" (B, K, 3),
        "anchor" (B, K, 2), "extent" (B, K, 3), "presence" (B, K), "surface_offset" (B, K): the
        points' mean distance from their faces along the normal, units of sigma (at most REACH's last, 1),
        opacity-weighted, no gradient; "sketch_mesh", "surface_mesh" (B, K, V, 3): those stages' vertices,
        faces self.mesh.faces}; scene frame."""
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
            "colour": colour[:, None],
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        box["anchor"] = anchor.unflatten(0, (b, n_slots))
        box["extent"] = extent.unflatten(0, (b, n_slots))
        box["presence"] = state["presence"].unflatten(0, (b, n_slots))
        view = {"image": image, "features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        sketch = self.sketch_layer(slots, self.mesh, state, frame)
        surface = self.surface_layer(sketch, self.mesh, state, view)
        points, normal = self.point_layer(surface, self.mesh, state, view)

        with torch.no_grad():
            off, weight = normal.abs(), points["opacity"]
            box["surface_offset"] = ((weight * off).sum(-1) / weight.sum(-1).clamp_min(1e-6)).unflatten(0, (b, n_slots))
        box["sketch_mesh"] = sketch["verts"].detach().unflatten(0, (b, n_slots))
        box["surface_mesh"] = surface["verts"].detach().unflatten(0, (b, n_slots))
        stages = [sketch["gaussians"], surface["gaussians"], points]
        return [batched(g, state) for g in stages], box
