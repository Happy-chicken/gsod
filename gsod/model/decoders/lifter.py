"""PixelLifter: the refine layers' read of view 0, Deformable DETR's attention on GaussianFormer's 3D
points. Per head, each Gaussian's centre and learned offsets in its own frame (units of its scale,
turned by its rotation), projected into view 0; there, its pixel features (the model's U-Net) and
rgb, gated by its slot's ownership (it reads only its own slot's pixels) and by its visibility in view 0
through its own object's Gaussians (self-occlusion: a point on the far side does not read the near
side's pixels; other objects in front already own those pixels)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gsod.utils.geometry import SceneFrame, project, quat_rotate, sphere_directions, view0_pixels
from gsod.utils.splatter import EPS2D

N_POINTS = 4  # learned points per head, besides the centre


def pixel_colours(mu: torch.Tensor, image: torch.Tensor, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, N, 3), view-0 image (B, 3, H, W) -> its colour at each point's
    view-0 pixel (B, N, 3), bilinear; the border colour outside the image."""
    h, w = image.shape[-2:]
    grid = ((view0_pixels(mu, frame) + 0.5) / image.new_tensor([w, h]) * 2 - 1)[:, :, None]  # (B, N, 1, 2)
    return F.grid_sample(image, grid, align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


def sample_own_pixels(
    points: torch.Tensor,
    attn: torch.Tensor,
    enc: torch.Tensor,
    image: torch.Tensor,
    frame: SceneFrame,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Each Gaussian's scene-frame points (B, K, G, M, 3), slot attention maps (B, K, s, s), encoder
    map (B, C, H, W), view-0 image (B, 3, H, W) -> at each point's view-0 pixel: [features, rgb,
    its slot's ownership] (B, K, G, M, C + 4); 0 outside the image."""
    b, k, g, m = points.shape[:4]
    h, w = image_size
    size = points.new_tensor([w, h])
    # Projected with their gradient (to the learned offsets; the Gaussians come in detached).
    uv = project((points.flatten(1, 3) - frame.origin[:, None]) @ frame.rot, frame.intrinsics)
    grid = (uv.unflatten(1, (k * g, m)) + 0.5) / size * 2 - 1  # (B, N, M, 2)

    def sample(x: torch.Tensor) -> torch.Tensor:  # (B, C, h, w) -> (B, N, M, C)
        return F.grid_sample(x, grid, align_corners=False).permute(0, 2, 3, 1)

    own_slot = torch.arange(k, device=points.device).repeat_interleave(g)  # slot of each Gaussian
    ownership = sample(attn).gather(-1, own_slot.view(1, -1, 1, 1).expand(b, -1, m, 1))
    return torch.cat([sample(enc), sample(image), ownership], -1).unflatten(1, (k, g))


@torch.no_grad()
def self_visibility(points: torch.Tensor, near: torch.Tensor, occluders: dict, frame: SceneFrame) -> torch.Tensor:
    """Scene-frame points (B, K, N, 3), how far in front of each an occluder must be (B, K, N), each
    object's opaque Gaussians "mu", "scale", "quat" (B, K, O, ...) -> each point's transmittance in view 0
    through its own object's Gaussians in front of it (B, K, N): 1 seen, 0 hidden. As the renderer
    blends them: each one's 2D footprint (its covariance projected, + EPS2D), alpha at most 0.99."""
    rot, k = frame.rot[:, None], frame.intrinsics[:, None]  # (B, 1, 3, 3)

    def camera(x: torch.Tensor) -> torch.Tensor:  # scene (B, K, N, 3) -> view 0's camera frame
        return (x - frame.origin[:, None, None]) @ rot

    p, o = camera(points), camera(occluders["mu"])
    uv_p, uv_o = project(p, k), project(o, k)
    # The occluders' 2D covariances: their axes (rows) in the camera frame, scaled; the projection's Jacobian.
    eye = torch.eye(3, device=o.device, dtype=o.dtype)
    quat = occluders["quat"][..., None, :].expand(*o.shape[:-1], 3, 4)
    axes = quat_rotate(F.normalize(quat, dim=-1), eye.expand(*o.shape[:-1], 3, 3)) @ rot[..., None, :, :]
    cov = (axes * occluders["scale"][..., None].square()).mT @ axes  # (B, K, O, 3, 3)
    z = o[..., 2].clamp_min(1e-4)
    fx, fy = frame.intrinsics[:, 0, 0, None, None], frame.intrinsics[:, 1, 1, None, None]
    zero = torch.zeros_like(z)
    jac = torch.stack(
        [
            torch.stack([fx / z, zero, -fx * o[..., 0] / z.square()], -1),
            torch.stack([zero, fy / z, -fy * o[..., 1] / z.square()], -1),
        ],
        -2,
    )  # (B, K, O, 2, 3)
    cov2 = jac @ cov @ jac.mT + EPS2D * eye[:2, :2]
    conic = torch.linalg.inv(cov2)
    d = uv_p[:, :, :, None] - uv_o[:, :, None]  # (B, K, N, O, 2)
    a, b, c = (conic[:, :, None, :, i, j] for i, j in ((0, 0), (0, 1), (1, 1)))
    power = -0.5 * (a * d[..., 0].square() + 2.0 * b * d[..., 0] * d[..., 1] + c * d[..., 1].square())
    alpha = power.exp().clamp(max=0.99)
    front = o[:, :, None, :, 2] < p[..., None, 2] - near[..., None]
    return torch.log1p(-alpha * front).sum(-1).exp()


class PixelLifter(nn.Module):
    """q -> what each Gaussian reads of its own slot in view 0 (to add to q)."""

    def __init__(self, z_dim: int, d: int, n_heads: int, image_size: tuple[int, int]):
        super().__init__()
        self.n_heads, self.image_size = n_heads, tuple(image_size)
        # q -> per head, N_POINTS offsets (units of the Gaussian's scale, its frame) and the weights of
        # those and the centre.
        self.to_offsets = nn.Linear(d, n_heads * N_POINTS * 3)
        self.to_weights = nn.Linear(d, n_heads * (N_POINTS + 1))
        # Each point's [read x (features, rgb), read, visibility, offset] -> its value, d / n_heads per head,
        # read = ownership x visibility (the offset's embedding, linear too, merged in: which side of the
        # Gaussian it was read on; the visibility: why nothing was read).
        self.value = nn.Linear(z_dim + 8, d)
        self.out = nn.Linear(d, d)  # zero at first: the refine starts from the sketch
        with torch.no_grad():  # one sigma out along fixed directions (each head its own) at first
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(sphere_directions(n_heads * N_POINTS).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(
        self,
        q: torch.Tensor,
        gaussians: dict[str, torch.Tensor],
        occluders: dict[str, torch.Tensor],
        image: torch.Tensor,
        features: torch.Tensor,
        attn: torch.Tensor,
        frame: SceneFrame,
    ) -> torch.Tensor:
        """q (B*K, G, d), the Gaussians' "mu", "scale", "quat" (B, K, G, ...), each object's opaque
        Gaussians that may hide them (B, K, O, ...), view 0 (B, 3, H, W), its pixel features (B, C, H, W),
        the object slots' attention (B, K, s, s) -> (B*K, G, d)."""
        g = {name: gaussians[name].detach().flatten(0, 1) for name in ("mu", "scale", "quat")}  # no gradient to them
        h, shape, per_head = self.n_heads, gaussians["mu"].shape[:2], N_POINTS + 1
        local = self.to_offsets(q).unflatten(-1, (h, N_POINTS, 3))
        local = torch.cat([torch.zeros_like(local[..., :1, :]), local], -2)  # and the centre: (B*K, G, h, per_head, 3)
        quat = g["quat"][:, :, None, None].expand(*local.shape[:-1], 4)
        points = g["mu"][:, :, None, None] + quat_rotate(quat, g["scale"][:, :, None, None] * local)
        points = points.flatten(2, 3).unflatten(0, shape)  # (B, K, G, h*per_head, 3)
        samples = sample_own_pixels(points, attn, features, image, frame, self.image_size)
        samples = samples.flatten(0, 1).unflatten(2, (h, per_head))  # (B*K, G, h, per_head, C + 4)
        # Hidden behind its own object if an occluder is in front by more than its Gaussian's largest scale.
        near = g["scale"].amax(-1)[:, :, None].expand(-1, -1, points.shape[3]).unflatten(0, shape)
        hide = {name: occluders[name].detach() for name in ("mu", "scale", "quat")}
        seen = self_visibility(points.detach().flatten(2, 3), near.flatten(2, 3), hide, frame)  # (B, K, G*h*per_head)
        seen = seen.flatten(0, 1).view(*samples.shape[:-1], 1)
        read = samples[..., -1:] * seen
        x = torch.cat([read * samples[..., :-1], read, seen, local], -1)
        w = self.value.weight.view(h, -1, x.shape[-1])  # each head its own value projection
        values = torch.einsum("...hmc,hdc->...hmd", x, w) + self.value.bias.view(h, 1, -1)
        weights = self.to_weights(q).unflatten(-1, (h, per_head)).softmax(-1)  # (B*K, G, h, per_head)
        return self.out((weights[..., None] * values).sum(-2).flatten(-2))
