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
                children (opacity = presence): it fills its silhouette in every view, no billboard.
4. Gaussians    one per face (Mesh.frames): at its centre, its axes the face's (an edge, the normal),
                its size sigma the face's (a pixel + half its mean edge) times exp(log-scales of its
                appearance): not flat.
5. Stages       each one a geometry decoder (the surface) and an appearance decoder (LookHead: the
                Gaussians' log-scales, colour, SH), residuals on the previous stage's.
                The sketch, from the slot alone: ShapeField (Unicorn's deformation field: slot and
                sphere direction -> a 3D offset); one token per face (slot + its direction), colour the
                slot's + a residual, no SH.
                The parents, reading view 0: a RefineLayer on vertex tokens (PixelLifter around each
                vertex, self-attention among them, FFN); each vertex moves along its normal, at most
                its edge length; each face's appearance from its vertices' tokens.
                The split: the same surface subdivided once (each face in 4): the sketch's field at the
                new vertices, the parents' moves averaged from their two parents.
                The children, one Gaussian per fine face, its token its parent face's + its direction:
                a PointLayer (PixelLifter, FFN; no self-attention); off the surface by at most one
                sigma and turned (PointHead), its opacity learned (holes), colour from view 0's pixel
                under it. Only they may leave the surface.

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
    subdivide,
)

# Attention area (fraction of tokens) at which a slot is fully present.
AREA_FULL = 0.006
# The sketch's and the parents' icosphere: 42 vertices, 80 faces (Gaussians). The children's: one level
# finer (162, 320), each face split in 4. Simple objects: Unicorn's 642 / 1280 would be more than needed.
COARSE_LEVEL = 1
# Initial box half side (units of R; an initial value, not a limit).
BOX_INIT = 0.25
# Transformer heads; RegionHead MLP width.
N_HEADS = 4
REGION_HIDDEN = 64
# A face's appearance (LookHead): log-scales (3), colour residual (3), SH degree 1 (9); the children's
# opacity after them.
LOOK = 15
SH1 = slice(6, 15)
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
    """Self-attention among a slot's vertices (pos, if given, added to its queries and keys:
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


class RefineLayer(nn.Module):
    """Vertex tokens + what each reads of its own slot in view 0 (PixelLifter around the vertex, within
    half its edges) -> a TransformerLayer among the vertices, its self-attention knowing where each is
    (tanh(p), its edges against the box)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.pos_embed = mlp(6, d, d)  # tanh(p) (3), log((mean edge + pixel) / box half size) (3)
        self.layer = TransformerLayer(d, N_HEADS)

    def forward(
        self, token: torch.Tensor, p: torch.Tensor, verts: torch.Tensor, mesh: Mesh, state: dict, view: dict
    ) -> torch.Tensor:
        """Vertex tokens (B*K, V, d), their box coordinates before tanh p and scene positions verts
        (B*K, V, 3); view 0's {"image", "features", "attn", "frame"} -> (B*K, V, d)."""
        verts = verts.detach()
        pixel = pixel_size(verts.unflatten(0, state["shape"]).flatten(1, 2), view["frame"]).view_as(verts[..., :1])
        spacing = mesh.spacing(verts)
        around = {
            "mu": verts,
            "scale": (0.5 * spacing + pixel).expand_as(verts),
            "quat": verts.new_tensor(IDENTITY).expand(*verts.shape[:-1], 4),
        }
        read = self.lifter(token, {name: x.unflatten(0, state["shape"]) for name, x in around.items()}, **view)
        size = ((spacing + pixel) / state["extent"][:, None]).log()
        pos = self.pos_embed(torch.cat([torch.tanh(p.detach()), size], -1))
        return self.layer(token + read, pos)


class PointLayer(nn.Module):
    """Face tokens + what each reads of its own slot in view 0 around its Gaussian (PixelLifter) -> FFN;
    no self-attention: the point-level refine is local (and there are many)."""

    def __init__(self, z_dim: int, d: int, image_size: tuple[int, int]):
        super().__init__()
        self.lifter = PixelLifter(z_dim, d, N_HEADS, image_size)
        self.norm = nn.LayerNorm(d)
        self.mlp = mlp(d, 2 * d, d, act=nn.GELU)

    def forward(self, token: torch.Tensor, gaussians: dict, view: dict) -> torch.Tensor:
        """Face tokens (B*K, F, d), their Gaussians "mu", "scale", "quat" (B, K, F, ...) -> (B*K, F, d)."""
        x = token + self.lifter(token, gaussians, **view)
        return x + self.mlp(self.norm(x))


class ObjectDecoder(nn.Module):
    """Object slots -> a closed surface in a box -> Gaussians on it, scene frame."""

    def __init__(
        self,
        z_dim: int,
        gaussians_per_slot: int,
        hidden_dim: int,
        image_size: tuple[int, int],
    ):
        """gaussians_per_slot: unused, the meshes set the counts (kept for older runs' configs)."""
        super().__init__()
        self.image_size = tuple(image_size)
        d = int(hidden_dim)
        self.d = d
        dirs, faces = icosphere(COARSE_LEVEL)
        fine_dirs, fine_faces, split_verts = subdivide(dirs, faces)
        self.coarse, self.fine = Mesh(dirs, faces), Mesh(fine_dirs, fine_faces)
        # The split: each fine vertex's two coarse parents, each fine face's coarse one.
        self.register_buffer("split_verts", split_verts, persistent=False)
        self.register_buffer("split_faces", torch.arange(faces.shape[0]).repeat(4), persistent=False)
        self.region = RegionHead(z_dim)
        self.slot_embed = nn.Linear(z_dim, d)
        self.dir_embed = mlp(3, d, d)
        self.sketch_shape, self.sketch_look = ShapeField(z_dim, d), zero_last(mlp(d, d, 6))  # no SH
        self.parent_layer = RefineLayer(z_dim, d, image_size)
        self.parent_shape, self.parent_look = zero_last(mlp(d, d, 1)), zero_last(mlp(d, d, LOOK))
        self.child_layer = PointLayer(z_dim, d, image_size)
        # PointHead: offset from the face (3, units of sigma, its axes), a rotation residual (4).
        self.child_point, self.child_look = zero_last(mlp(d, d, 7)), zero_last(mlp(d, d, LOOK + 1))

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
        "anchor" (B, K, 2), "extent" (B, K, 3), "presence" (B, K), "surface_offset" (B, K): the
        children's mean distance from their faces along the normal, units of sigma (at most 1),
        opacity-weighted, no gradient}; scene frame."""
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
        z = self.slot_embed(slots)[:, None]  # (B*K, 1, d)
        coarse, fine = self.coarse, self.fine

        # The sketch: the sphere deformed by the slot alone; its faces' appearance from the slot too.
        p0 = coarse.dirs + self.sketch_shape(slots, coarse.dirs)  # (B*K, V, 3)
        verts0, faces0 = self.surface(p0, coarse, state, frame)
        h0 = z + self.dir_embed(coarse.face_dirs)  # (B*K, F, d)
        look0 = F.pad(self.sketch_look(h0), (0, LOOK - 6))  # SH 0
        sketch = self.dress(faces0, look0, state["colour"], state)

        # The parents: the vertices read view 0 and move along their normals; the faces' appearance.
        q = self.parent_layer(z + self.dir_embed(coarse.dirs), p0, verts0, coarse, state, view)
        p = p0.detach()
        step = torch.tanh(self.parent_shape(q)) * coarse.spacing(p) * coarse.vertex_normals(p)
        _, faces1 = self.surface(p0 + step, coarse, state, frame)
        h1 = h0 + q[:, coarse.faces].mean(2)
        look1 = look0 + self.parent_look(h1)
        parents = self.dress(faces1, look1, state["colour"], state)

        # The split: the same surface, each face in 4.
        p2 = fine.dirs + self.sketch_shape(slots, fine.dirs) + step[:, self.split_verts].mean(2)
        _, faces2 = self.surface(p2, fine, state, frame)
        h2 = h1[:, self.split_faces] + self.dir_embed(fine.face_dirs)
        look2 = look1[:, self.split_faces]
        look2 = torch.cat([look2[..., :3], torch.zeros_like(look2[..., 3:6]), look2[..., 6:]], -1)  # colour: pixels'

        # The children: each face's Gaussian refined at point level, reading view 0 around it.
        at = {"mu": faces2["mu"], "scale": faces2["sigma"] * look2[..., :3].exp(), "quat": faces2["quat"]}
        t = self.child_layer(h2, {name: x.unflatten(0, state["shape"]) for name, x in at.items()}, view)
        point, look = self.child_point(t), self.child_look(t)
        mu = faces2["mu"] + quat_rotate(faces2["quat"], faces2["sigma"] * torch.tanh(point[..., :3]))
        turn = F.normalize(point[..., 3:] + point.new_tensor(IDENTITY), dim=-1)
        moved = {"mu": mu, "quat": quat_mul(faces2["quat"], turn), "sigma": faces2["sigma"]}
        base = pixel_colours(mu.unflatten(0, state["shape"]).flatten(1, 2), image, frame).reshape(mu.shape)
        children = self.dress(moved, look2 + look[..., :LOOK], base, state)
        children["opacity"] = torch.sigmoid(look[..., LOOK]) * state["presence"][:, None]
        with torch.no_grad():
            off, weight = torch.tanh(point[..., 2]).abs(), children["opacity"]
            box["surface_offset"] = ((weight * off).sum(-1) / weight.sum(-1).clamp_min(1e-6)).unflatten(0, (b, n_slots))

        stages = [sketch, parents, children]
        return [{name: x.unflatten(0, state["shape"]) for name, x in g.items()} for g in stages], box

    @staticmethod
    def surface(p: torch.Tensor, mesh: Mesh, state: dict, frame: SceneFrame) -> tuple[torch.Tensor, dict]:
        """Vertices in box coordinates before tanh (B*K, V, 3) -> in the scene (B*K, V, 3), inside the
        box; their faces' Mesh.frames."""
        verts = box_position(p, state)
        centre = verts[:, mesh.faces].mean(2)
        pixel = pixel_size(centre.unflatten(0, state["shape"]).flatten(1, 2), frame).view_as(centre[..., :1])
        return verts, mesh.frames(verts, pixel)

    @staticmethod
    def dress(faces: dict, look: torch.Tensor, base: torch.Tensor, state: dict) -> dict[str, torch.Tensor]:
        """Faces' "mu", "quat", "sigma" (B*K, F, ...), their appearance (B*K, F, LOOK), base colours
        (B*K, F or 1, 3) -> Gaussians (B*K, F, ...), opacity the slot's presence."""
        return {
            "mu": faces["mu"],
            "scale": faces["sigma"] * look[..., :3].exp(),
            "quat": faces["quat"],
            "opacity": state["presence"][:, None].expand(look.shape[:2]),
            "rgb": shift_colour(base, look[..., 3:6]),
            "sh1": look[..., SH1].unflatten(-1, (3, 3)),
        }
