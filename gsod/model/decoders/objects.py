"""Object decoder (Unicorn's, on Gaussians): slot -> pose -> a closed surface in the object's own
frame -> a Gaussian per face.

1. pose     PoseHead: anchor (anchor_init + a shift), yaw (+ a quarter-turn hypothesis), half sizes s.
            A canonical point p sits at anchor + R(yaw) (s * p), height s_z (p_z + 1): p_z = -1 is the floor.
2. surface  ellipsoid + shared template + the slot's own deformation, in canonical coordinates.
3. stages   SketchLayer (slot) -> SurfaceLayer x SURFACE_STEPS (vertices move) -> PointLayer (Gaussians
            move, opacity).

Opacity x presence (attention area / AREA_FULL, at most 1): the attention decides whether a slot shows.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gsod.model.decoders.background import BACKGROUND_THICKNESS, FLOOR_HALF
from gsod.model.layers import mlp, shift_colour
from gsod.model.decoders.lifter import PixelLifter
from gsod.utils.geometry import (
    SceneFrame,
    camera_directions,
    icosphere,
    mesh_edges,
    pixel_size,
    quat_from_matrix,
    quat_mul,
    quat_rotate,
    rotate_sh1,
    yaw_matrix,
)

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# Icosphere level: 162 vertices, 320 faces (Gaussians).
MESH_LEVEL = 2
# Initial half size of an object's frame (units of R).
SCALE_INIT = 0.25
# Softplus sharpness of the floor bound (1 / R).
FLOOR_SHARPNESS = 100.0
# Half axes of the initial surface; x longest, so a quarter turn is not a swap of sizes.
ELLIPSOID = (1.0, 0.75, 1.0)
# Unicorn's progressive conditioning (fractions of training): at first pose and template alone; the
# shape code opens to CODE_DIMS[i] dims at CODE_STEPS[i], all at the last; appearance, then moves, after.
CODE_STEPS = (0.0, 0.15, 0.25, 0.35)
CODE_DIMS = (0, 2, 8)
LOOK_START = 0.15  # appearance residuals (scale, colour, SH): before, an opaque mesh in the slot's colour
MOVE_START = 0.35  # surface and point moves
# Yaw hypotheses, quarter turns apart (Unicorn's pose candidates): training takes each object's best.
N_YAWS = 4
QUARTER = math.pi / 2
# SurfaceLayer iterations (shared weights; each reads view 0 again and moves up to an edge).
SURFACE_STEPS = 3
# Transformer heads; PoseHead MLP width.
N_HEADS = 4
POSE_HIDDEN = 64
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


def frame_arrow(anchor: torch.Tensor, scale: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Anchor (..., 2), half sizes (..., 3), yaw (...) -> the frame's +x arrow (..., 2, 3): its centre, tip."""
    centre = torch.cat([anchor, scale[..., 2:]], -1)
    forward = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1) * scale[..., :1]
    return torch.stack([centre, centre + forward], -2)


class PoseHead(nn.Module):
    """Slot + its tokens (PointNet-style: token and place relative to the slot's centre, then the
    attention-weighted mean) -> anchor, half sizes, yaw relative to view 0's ray; 0 at first."""

    def __init__(self, z_dim: int):
        super().__init__()
        self.token = nn.Linear(z_dim, POSE_HIDDEN)
        self.where = nn.Linear(2, POSE_HIDDEN)
        # shift along, across, log half sizes (3), yaw (cos, sin), the hypotheses' logits
        self.mlp = mlp(z_dim + POSE_HIDDEN, POSE_HIDDEN, 7 + N_YAWS)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()
            self.mlp[-1].bias[5] = 1.0  # yaw: 0 relative to the ray

    def forward(
        self,
        slots: torch.Tensor,
        tokens: torch.Tensor,
        attn: torch.Tensor,
        anchor_init: torch.Tensor,
        ray: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """slots (B, K, C), tokens (B, N, C), attn (B, K, N), anchor_init, ray (B*K, 3) -> anchor, scale, yaw,
        the yaw hypotheses' logits (B*K, N_YAWS)."""
        side = math.isqrt(tokens.shape[1])
        lin = (torch.arange(side, device=tokens.device, dtype=tokens.dtype) + 0.5) / side * 2.0 - 1.0
        vv, uu = torch.meshgrid(lin, lin, indexing="ij")
        grid = torch.stack([uu, vv], -1).reshape(-1, 2)  # (N, 2) token centres in view 0, [-1, 1]
        weight = attn / attn.sum(-1, keepdim=True).clamp_min(1e-8)  # (B, K, N)
        centre = weight @ grid  # (B, K, 2)
        h = torch.relu(self.token(tokens)[:, None] + self.where(grid - centre[..., None, :]))  # (B, K, N, H)
        parts = (weight[..., None] * h).sum(-2)  # (B, K, H)
        raw = self.mlp(torch.cat([slots, parts], -1).flatten(0, 1))
        along = F.normalize(ray[:, :2], dim=-1)  # the ray, seen from above
        across = torch.stack([-along[:, 1], along[:, 0]], -1)
        shift = SCALE_INIT * raw[:, :2]
        anchor = anchor_init[:, :2] + shift[:, :1] * along + shift[:, 1:] * across
        scale = SCALE_INIT * torch.exp(raw[:, 2:5])
        yaw = torch.atan2(along[:, 1], along[:, 0]) + torch.atan2(raw[:, 6], raw[:, 5])
        return anchor, scale, yaw, raw[:, 7:]


def frame_position(p: torch.Tensor, state: dict) -> torch.Tensor:
    """Canonical points (B*K, N, 3) -> scene (B*K, N, 3); a softplus keeps them above the floor."""
    s = state["scale"][:, None]
    xy = state["anchor"][:, None] + (s[..., :2] * p[..., :2]) @ state["turn"][:, :2, :2].mT
    z = s[..., 2:] * (p[..., 2:] + 1.0)
    z = BACKGROUND_THICKNESS + F.softplus(z - BACKGROUND_THICKNESS, beta=FLOOR_SHARPNESS)
    return torch.cat([xy, z], -1)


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
        """Vertices (B*K, V, 3), a view-0 pixel per face (B*K, F, 1) -> per face "mu" (centre), "quat"
        (first edge, normal last), "sigma" (pixel + half the mean edge)."""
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
    """Unicorn's deformation field: slot, sphere direction -> 3D offset (box coordinates), 0 at first."""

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


# Each stage's output, a plain dict (B*K, ...): "p" the vertices in canonical coordinates and
# "verts" in the scene (V, 3); "at" each face's frame ("mu", "quat", "sigma"); "look" each face's
# appearance (F, LOOK); tokens "vertex" (V, d) and "face" (F, d); "gaussians" one per face.


def batched(g: dict, state: dict) -> dict:
    """(B*K, ...) -> (B, K, ...)."""
    return {name: x.unflatten(0, state["shape"]) for name, x in g.items()}


def place(p: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> tuple[torch.Tensor, dict]:
    """Canonical vertices (B*K, V, 3) -> scene vertices, their faces' Mesh.frames."""
    verts = frame_position(p, state)
    centre = verts[:, mesh.faces].mean(2)
    pixel = pixel_size(centre.unflatten(0, state["shape"]).flatten(1, 2), frame).view_as(centre[..., :1])
    return verts, mesh.frames(verts, pixel)


def dress(at: dict, look: torch.Tensor, base: torch.Tensor, state: dict) -> dict[str, torch.Tensor]:
    """Face frames, appearance (B*K, F, LOOK; SH in the object's frame), base colour -> Gaussians."""
    look = state["look"] * look
    return {
        "mu": at["mu"],
        "scale": at["sigma"] * look[..., :3].exp(),
        "quat": at["quat"],
        "opacity": state["presence"][:, None].expand(look.shape[:2]),
        "rgb": shift_colour(base, look[..., 3:6]),
        "sh1": rotate_sh1(look[..., SH1].unflatten(-1, (3, 3)), state["turn"]),
    }


class SketchLayer(nn.Module):
    """Slot -> ellipsoid + template + ShapeField; per-face log-scales and colour (no SH)."""

    def __init__(self, z_dim: int, d: int, dirs: torch.Tensor):
        super().__init__()
        self.register_buffer("ellipsoid", dirs * torch.tensor(ELLIPSOID), persistent=False)  # (V, 3)
        self.template = nn.Parameter(torch.zeros_like(dirs))  # shared by every object, canonical
        self.slot_embed = nn.Linear(z_dim, d)
        self.dir_embed = mlp(3, d, d)
        self.shape = ShapeField(z_dim, d)
        self.look = zero_last(mlp(d, d, 6))  # log-scales, colour; no SH

    def forward(self, slots: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> dict:
        """Object slots (B*K, C) -> the stage (see above)."""
        z = self.slot_embed(slots)[:, None]  # (B*K, 1, d)
        p = self.ellipsoid + self.template + self.shape(slots * state["code"], mesh.dirs)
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
    """Vertex tokens: PixelLifter, self-attention, FFN. Each vertex moves along its normal (at most an
    edge); appearance residuals per face."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # p (3), log((mean edge + pixel) / the frame's half sizes) (3)
        self.layer = TransformerLayer(d, N_HEADS)
        self.shape = zero_last(mlp(d, d, 1))
        self.look = zero_last(mlp(d, d, LOOK))

    def forward(self, prev: dict, mesh: Mesh, state: dict, view: dict) -> dict:
        """The previous stage; view 0's {"features", "attn", "frame"} -> this stage."""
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
        size = ((spacing + pixel) / state["scale"][:, None]).log()
        q = self.layer(prev["vertex"] + read, self.pos_embed(torch.cat([prev["p"].detach(), size], -1)))

        p = prev["p"].detach()
        p = prev["p"] + state["move"] * torch.tanh(self.shape(q)) * mesh.spacing(p) * mesh.vertex_normals(p)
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
    """Face tokens: PixelLifter, self-attention, FFN. Each Gaussian moves off its face (at most REACH sigma)
    and turns; appearance residuals on the surface's, learned opacity."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # p of the face's centre (3), log(sigma / the frame's half sizes) (3)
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
        centre = prev["p"].detach()[:, mesh.faces].mean(2)
        size = (at["sigma"].detach() / state["scale"][:, None]).log()
        t = self.layer(prev["face"] + read, self.pos_embed(torch.cat([centre, size], -1)))
        point, look = self.shape(t), self.look(t)
        offset = state["move"] * self.reach * torch.tanh(point[..., :3])
        mu = at["mu"] + quat_rotate(at["quat"], at["sigma"] * offset)
        turn = F.normalize(point[..., 3:] + point.new_tensor(IDENTITY), dim=-1)
        moved = {"mu": mu, "quat": quat_mul(at["quat"], turn), "sigma": at["sigma"]}
        gaussians = dress(moved, prev["look"] + look[..., :LOOK], state["colour"], state)
        gaussians["opacity"] = torch.sigmoid(look[..., LOOK]) * state["presence"][:, None]
        return gaussians, offset[..., 2]


class ObjectDecoder(nn.Module):
    """Object slots -> pose -> SketchLayer -> SurfaceLayer x SURFACE_STEPS -> PointLayer, scene frame."""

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
        self.pose = PoseHead(z_dim)
        self.sketch_layer = SketchLayer(z_dim, d, self.mesh.dirs)
        self.surface_layer = SurfaceLayer(z_dim, d, image_size)
        self.point_layer = PointLayer(z_dim, d, image_size)
        # The schedule's gates; fully open unless training sets them (set_progress).
        self.register_buffer("code", torch.ones(z_dim), persistent=False)
        self.register_buffer("look", torch.ones(()), persistent=False)
        self.register_buffer("move", torch.ones(()), persistent=False)

    def set_progress(self, progress: float) -> None:
        """Fraction of training done -> the gates: shape-code dims, appearance residuals, moves."""
        opened = sum(progress >= start for start in CODE_STEPS)
        dims = (*CODE_DIMS, self.code.numel())[opened - 1]
        self.code.copy_(torch.arange(self.code.numel(), device=self.code.device) < dims)
        self.look.fill_(float(progress >= LOOK_START))
        self.move.fill_(float(progress >= MOVE_START))

    def place_frames(
        self, slots: torch.Tensor, attn: torch.Tensor, tokens: torch.Tensor, colours: torch.Tensor, frame: SceneFrame
    ) -> tuple[torch.Tensor, dict, dict]:
        """Slots, attention, DINO tokens, token colours, view 0 -> slots (B*K, C), state (yaw before its
        hypothesis), pose {"anchor_init", "anchor", "scale", "presence", "yaw_logits"} (B, K, ...)."""
        b, n_slots = slots.shape[:2]
        anchor_init, colour = init_attention_anchor(attn, colours, frame, self.image_size)
        ray = F.normalize(anchor_init - frame.origin[:, None], dim=-1)  # camera -> anchor_init
        anchor, scale, yaw, logits = self.pose(slots, tokens, attn, anchor_init.flatten(0, 1), ray.flatten(0, 1))
        state = {
            "anchor": anchor,
            "scale": scale,
            "yaw": yaw,
            "code": self.code,
            "look": self.look,
            "move": self.move,
            "colour": colour.flatten(0, 1)[:, None],
            "presence": (attn.detach().mean(-1).flatten() / AREA_FULL).clamp(max=1.0),
            "shape": (b, n_slots),
        }
        pose = {"anchor_init": anchor_init}
        for name, x in (("anchor", anchor), ("scale", scale), ("presence", state["presence"]), ("yaw_logits", logits)):
            pose[name] = x.unflatten(0, (b, n_slots))
        return slots.flatten(0, 1), state, pose

    @torch.no_grad()
    def candidates(
        self, slots: torch.Tensor, attn: torch.Tensor, tokens: torch.Tensor, colours: torch.Tensor, frame: SceneFrame
    ) -> list[dict[str, torch.Tensor]]:
        """Slots, attention, DINO tokens, token colours, view 0 -> the sketch (B, K, F, ...) under each yaw
        hypothesis."""
        slots, state, _ = self.place_frames(slots, attn, tokens, colours, frame)
        sketches = []
        for h in range(N_YAWS):
            state["turn"] = yaw_matrix(state["yaw"] + QUARTER * h)
            sketches.append(batched(self.sketch_layer(slots, self.mesh, state, frame)["gaussians"], state))
        return sketches

    def forward(
        self,
        slots: torch.Tensor,
        attn: torch.Tensor,
        tokens: torch.Tensor,
        colours: torch.Tensor,
        frame: SceneFrame,
        features: torch.Tensor,
        choice: torch.Tensor | None = None,
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        """Slots, attention, DINO tokens, token colours, view 0, each object's yaw hypothesis (B, K; None:
        the likeliest) -> [sketch, each surface step, points] Gaussians (B, K, F, ...); pose."""
        b, n_slots = slots.shape[:2]
        side = math.isqrt(attn.shape[-1])
        slots, state, pose = self.place_frames(slots, attn, tokens, colours, frame)
        if choice is None:
            choice = pose["yaw_logits"].argmax(-1)
        yaw = state["yaw"] + QUARTER * choice.flatten()
        state["turn"] = yaw_matrix(yaw)  # the object's frame -> the scene's
        pose["yaw"] = yaw.unflatten(0, (b, n_slots))
        view = {"features": features, "attn": attn.unflatten(2, (side, side)), "frame": frame}

        sketch = self.sketch_layer(slots, self.mesh, state, frame)
        surfaces = [sketch]
        for _ in range(SURFACE_STEPS):
            surfaces.append(self.surface_layer(surfaces[-1], self.mesh, state, view))
        surface = surfaces[-1]
        points, normal = self.point_layer(surface, self.mesh, state, view)

        with torch.no_grad():
            off, weight = normal.abs(), points["opacity"]
            offset = (weight * off).sum(-1) / weight.sum(-1).clamp_min(1e-6)
            pose["surface_offset"] = offset.unflatten(0, (b, n_slots))
        pose["sketch_mesh"] = sketch["verts"].detach().unflatten(0, (b, n_slots))
        pose["surface_mesh"] = surface["verts"].detach().unflatten(0, (b, n_slots))
        pose["canonical_mesh"] = surface["p"].detach().unflatten(0, (b, n_slots))
        stages = [stage["gaussians"] for stage in surfaces] + [points]
        return [batched(g, state) for g in stages], pose

    def template(self) -> torch.Tensor:
        """The shared template (V, 3), canonical coordinates."""
        return (self.sketch_layer.ellipsoid + self.sketch_layer.template).detach()
