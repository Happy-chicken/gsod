"""Object decoder: slot -> an initial ellipsoid on the floor -> a closed surface from it -> a Gaussian per face.

1. ellipsoid  EllipsoidHead: centre above anchor_init + a shift, three half axes; vertices p in its
              coordinates (unit sphere at first), bottom on the floor.
2. stages     SketchLayer (slot) -> SurfaceLayer x SURFACE_STEPS (vertices move) -> PointLayer (Gaussians
              leave the surface, opacity). Sketch and surface Gaussians sit on the mesh.

Opacity x presence (attention area / AREA_FULL, at most 1): the attention decides whether a slot shows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import colour_logit, mlp
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.decoders.mesh import Mesh, icosphere
from gsod.utils.geometry import (
    SceneFrame,
    camera_directions,
    pixel_size,
    quat_mul,
    quat_rotate,
)

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Icosphere level: 162 vertices, 320 faces (Gaussians).
MESH_LEVEL = 2
# Initial ellipsoid half axis (units of R).
AXES_INIT = 0.2
# Vertices stay above the floor's Gaussians through a softplus this sharp (1 / units of R).
FLOOR_SHARPNESS = 100.0
# SurfaceLayer iterations (shared weights; each reads view 0 again and moves up to an edge).
SURFACE_STEPS = 3
# Transformer heads; EllipsoidHead MLP width.
N_HEADS = 4
REGION_HIDDEN = 64
# A face's appearance (LookHead): log-scales (3), colour residual (3), SH degree 1 (9); the points'
# opacity after them.
LOOK = 15
SH1 = slice(6, 15)
# Max offset of a point-level Gaussian from its face, units of sigma: in-plane (2), normal (1).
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


class EllipsoidHead(nn.Module):
    """Slot -> the initial ellipsoid: anchor (anchor_init + a shift along / across view 0's ray), half
    axes; units of AXES_INIT, zero at first."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.mlp = mlp(z_dim, REGION_HIDDEN, 5)  # shift along, shift across, log (ex, ey, ez)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(
        self, slots: torch.Tensor, anchor_init: torch.Tensor, ray: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """slots (K, C), anchor_init, ray (K, 3) -> anchor on the floor (K, 2), half axes (K, 3)."""
        raw = self.mlp(slots)
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = AXES_INIT * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        return anchor, AXES_INIT * torch.exp(raw[:, 2:])


def ellipsoid_position(p: torch.Tensor, state: dict) -> torch.Tensor:
    """Ellipsoid coordinates (B*K, N, 3) -> scene (B*K, N, 3): linear, z from the floor, kept above it."""
    axes = state["axes"][:, None]
    xy = state["anchor"][:, None] + axes[..., :2] * p[..., :2]
    z = axes[..., 2:] * (p[..., 2:] + 1.0) - BACKGROUND_THICKNESS
    return torch.cat([xy, BACKGROUND_THICKNESS + F.softplus(z, beta=FLOOR_SHARPNESS)], -1)


def zero_last(net: nn.Sequential) -> nn.Sequential:
    """net, its last layer zero: its output 0 at first."""
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.zero_()
    return net


class ShapeField(nn.Module):
    """Unicorn's deformation field: slot, sphere direction -> 3D offset (ellipsoid coordinates), 0 at first."""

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


@dataclass
class Geometry:
    """A slot's shape (B*K, ...): mesh vertices p (V, 3, ellipsoid coordinates) and verts (V, 3, scene); a
    frame per Gaussian: mu (F, 3), quat (F, 4), sigma (F, 1)."""

    p: torch.Tensor
    verts: torch.Tensor
    mu: torch.Tensor
    quat: torch.Tensor
    sigma: torch.Tensor


@dataclass
class Appearance:
    """Per Gaussian (B*K, F, ...): log-scales (3, units of sigma), colour logit (3), SH degree 1 (3, 3),
    opacity."""

    log_scale: torch.Tensor
    colour: torch.Tensor
    sh1: torch.Tensor
    opacity: torch.Tensor

    def shifted(self, residual: torch.Tensor) -> Appearance:
        """Residual (B*K, F, LOOK): log-scales, colour logit, SH -> this appearance moved by it."""
        return replace(
            self,
            log_scale=self.log_scale + residual[..., :3],
            colour=self.colour + residual[..., 3:6],
            sh1=self.sh1 + residual[..., SH1].unflatten(-1, (3, 3)),
        )


@dataclass
class Object:
    """A slot's Gaussians as geometry and appearance (B*K, ...)."""

    geometry: Geometry
    appearance: Appearance

    def gaussians(self) -> dict[str, torch.Tensor]:
        """-> the splatter's Gaussians (B*K, F, ...)."""
        geo, look = self.geometry, self.appearance
        return {
            "mu": geo.mu,
            "scale": geo.sigma * look.log_scale.exp(),
            "quat": geo.quat,
            "opacity": look.opacity,
            "rgb": torch.sigmoid(look.colour),
            "sh1": look.sh1,
        }


# Each layer also passes on its tokens: "vertex" (B*K, V, d), "face" (B*K, F, d).


def unflatten_slots(g: dict, state: dict) -> dict:
    """(B*K, ...) -> (B, K, ...)."""
    return {name: x.unflatten(0, state["shape"]) for name, x in g.items()}


def mesh_to_scene(p: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> Geometry:
    """Vertices in ellipsoid coordinates (B*K, V, 3) -> the geometry: them in the scene, their faces' frames."""
    verts = ellipsoid_position(p, state)
    centre = verts[:, mesh.faces].mean(2)
    pixel = pixel_size(centre.unflatten(0, state["shape"]).flatten(1, 2), frame).view_as(centre[..., :1])
    return Geometry(p=p, verts=verts, **mesh.frames(verts, pixel))


class SketchLayer(nn.Module):
    """Slot -> the initial ellipsoid + ShapeField; per-face log-scales and colour (no SH)."""

    def __init__(self, z_dim: int, d: int):
        super().__init__()
        self.slot_embed = nn.Linear(z_dim, d)
        self.dir_embed = mlp(3, d, d)
        self.shape = ShapeField(z_dim, d)
        self.look = zero_last(mlp(d, d, 6))  # log-scales, colour; no SH

    def forward(self, slots: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> tuple[Object, dict]:
        """Object slots (B*K, C) -> the sketch, its tokens."""
        z = self.slot_embed(slots)[:, None]  # (B*K, 1, d)
        p = mesh.dirs + self.shape(slots, mesh.dirs)
        face = z + self.dir_embed(mesh.face_dirs)
        look = self.look(face)
        appearance = Appearance(
            log_scale=look[..., :3],
            colour=colour_logit(state["colour"]) + look[..., 3:],
            sh1=look.new_zeros(*look.shape[:2], 3, 3),
            opacity=state["presence"][:, None].expand(look.shape[:2]),
        )
        tokens = {"vertex": z + self.dir_embed(mesh.dirs), "face": face}
        return Object(mesh_to_scene(p, mesh, state, frame), appearance), tokens


class SurfaceLayer(nn.Module):
    """Vertex tokens: PixelLifter, self-attention, FFN. Each vertex moves along its normal (at most an
    edge); appearance residuals per face."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # p (3), log((mean edge + pixel) / half axes) (3)
        self.layer = TransformerLayer(d, N_HEADS)
        self.shape = zero_last(mlp(d, d, 1))
        self.look = zero_last(mlp(d, d, LOOK))

    def forward(self, prev: Object, tokens: dict, mesh: Mesh, state: dict, view: dict) -> tuple[Object, dict]:
        """The previous stage, its tokens; view 0's {"features", "attn", "frame"} -> this stage, its tokens."""
        geo = prev.geometry
        verts = geo.verts.detach()
        pixel = pixel_size(verts.unflatten(0, state["shape"]).flatten(1, 2), view["frame"]).view_as(verts[..., :1])
        spacing = mesh.spacing(verts)
        around = {
            "mu": verts,
            "scale": (0.5 * spacing + pixel).expand_as(verts),
            "quat": verts.new_tensor(IDENTITY).expand(*verts.shape[:-1], 4),
        }
        surface = unflatten_slots(prev.gaussians(), state)  # the previous closed surface hides its far side
        read = self.lifter(tokens["vertex"], unflatten_slots(around, state), surface, **view)
        size = ((spacing + pixel) / state["axes"][:, None]).log()
        q = self.layer(tokens["vertex"] + read, self.pos_embed(torch.cat([geo.p.detach(), size], -1)))

        p = geo.p.detach()
        p = geo.p + torch.tanh(self.shape(q)) * mesh.spacing(p) * mesh.vertex_normals(p)
        face = tokens["face"] + q[:, mesh.faces].mean(2)
        moved = Object(mesh_to_scene(p, mesh, state, view["frame"]), prev.appearance.shifted(self.look(face)))
        return moved, {"vertex": q, "face": face}


class PointLayer(nn.Module):
    """Face tokens: PixelLifter, self-attention, FFN. Each Gaussian moves off its face (at most REACH sigma)
    and turns; appearance residuals on the surface's, learned opacity."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # p of the face's centre (3), log(sigma / half axes) (3)
        self.layer = TransformerLayer(d, N_HEADS)
        self.shape = zero_last(mlp(d, d, 7))  # offset (3, units of sigma, the face's axes), rotation residual (4)
        self.look = zero_last(mlp(d, d, LOOK + 1))  # and the opacity
        self.register_buffer("reach", torch.tensor(REACH), persistent=False)

    def forward(self, prev: Object, tokens: dict, mesh: Mesh, state: dict, view: dict) -> tuple[Object, torch.Tensor]:
        """The surface, its tokens; view 0 -> the points, each one's offset along its face's normal (B*K, F),
        units of sigma."""
        geo = prev.geometry
        surface = unflatten_slots(prev.gaussians(), state)
        read = self.lifter(tokens["face"], surface, surface, **view)  # the surface's Gaussians, hidden by its far side
        centre = geo.p.detach()[:, mesh.faces].mean(2)
        size = (geo.sigma.detach() / state["axes"][:, None]).log()
        t = self.layer(tokens["face"] + read, self.pos_embed(torch.cat([centre, size], -1)))
        point, look = self.shape(t), self.look(t)
        offset = self.reach * torch.tanh(point[..., :3])
        turn = F.normalize(point[..., 3:] + point.new_tensor(IDENTITY), dim=-1)
        geometry = replace(geo, mu=geo.mu + quat_rotate(geo.quat, geo.sigma * offset), quat=quat_mul(geo.quat, turn))
        opacity = torch.sigmoid(look[..., LOOK]) * state["presence"][:, None]
        appearance = replace(prev.appearance.shifted(look[..., :LOOK]), opacity=opacity)
        return Object(geometry, appearance), offset[..., 2]


class ObjectDecoder(nn.Module):
    """Object slots -> ellipsoid -> SketchLayer -> SurfaceLayer x SURFACE_STEPS -> PointLayer, scene frame."""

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
        self.mesh = Mesh(*icosphere(MESH_LEVEL))
        self.ellipsoid = EllipsoidHead(z_dim)
        self.sketch_layer = SketchLayer(z_dim, d)
        self.surface_layer = SurfaceLayer(z_dim, d, image_size)
        self.point_layer = PointLayer(z_dim, d, image_size)

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        features: torch.Tensor,
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        """Slots (B, K, C), attention (B, K, N), token colours (B, N, 3), view 0 -> [sketch, each surface
        step, points] Gaussians (B, K, F, ...); pose (anchor_init, anchor, axes, presence, surface_offset, meshes)."""
        b, n_slots = slots.shape[:2]
        side = math.isqrt(attn.shape[-1])
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        pose = {"anchor_init": anchor_init}
        slots, anchor_init, ray, colour = (x.flatten(0, 1) for x in (slots, anchor_init, ray, colour))
        anchor, axes = self.ellipsoid(slots, anchor_init, ray)
        state = {
            "anchor": anchor,
            "axes": axes,
            "colour": colour[:, None],
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        pose["anchor"] = anchor.unflatten(0, (b, n_slots))
        pose["axes"] = axes.unflatten(0, (b, n_slots))
        pose["presence"] = state["presence"].unflatten(0, (b, n_slots))
        view = {"features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        sketch, tokens = self.sketch_layer(slots, self.mesh, state, frame)
        surfaces = [sketch]
        for _ in range(SURFACE_STEPS):
            surface, tokens = self.surface_layer(surfaces[-1], tokens, self.mesh, state, view)
            surfaces.append(surface)
        points, normal = self.point_layer(surface, tokens, self.mesh, state, view)

        with torch.no_grad():
            off, weight = normal.abs(), points.appearance.opacity
            offset = (weight * off).sum(-1) / weight.sum(-1).clamp_min(1e-6)
            pose["surface_offset"] = offset.unflatten(0, (b, n_slots))
        pose["sketch_mesh"] = sketch.geometry.verts.detach().unflatten(0, (b, n_slots))
        pose["surface_mesh"] = surface.geometry.verts.detach().unflatten(0, (b, n_slots))
        return [unflatten_slots(stage.gaussians(), state) for stage in surfaces + [points]], pose
