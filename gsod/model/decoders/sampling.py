"""Reading view 0 at 3D points: projection, a valid mask, and the maps the object decoder samples.

    ImageRead   one decoder sub-layer: each Gaussian reads N_POINTS points around its view-0 pixel
                (deformable sampling: offsets and weights from its feature; offsets in units of its
                own size projected at its depth), with its slot's ownership as a bias, its depth
                relative to the view-0 depth map, and a valid mask (in the image, in front of the camera).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from gsod.utils.geometry import SceneFrame, project

N_POINTS = 4  # points each Gaussian reads per layer
OFFSET_INIT = 2.0  # initial ring radius, units of the Gaussian's size projected at its depth
OWN_FLOOR = 1e-4  # log-ownership bias floor
MIN_DEPTH = 1e-3  # in front of the camera (scene units)
MASKED = -1e4  # logit of an invalid point


@dataclass
class View:
    """View 0 as the object decoder reads it. maps (B, C, s, s): DINO + U-Net features; rgb
    (B, 3, H, W); depth (B, 1, H, W) camera depth in scene units; own (B, K, s, s) object slots'
    attention."""

    frame: SceneFrame
    image_size: tuple[int, int]
    maps: torch.Tensor
    rgb: torch.Tensor
    depth: torch.Tensor
    own: torch.Tensor

    @property
    def channels(self) -> int:
        """Per point: maps, rgb, ownership."""
        return self.maps.shape[1] + 4

    def project(self, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scene-frame points (B, P, 3) -> view-0 pixels (B, P, 2), camera depth (B, P)."""
        cam = (mu - self.frame.origin[:, None]) @ self.frame.rot
        return project(cam, self.frame.intrinsics), cam[..., 2]

    def read(self, uv: torch.Tensor, depth_mode: str = "bilinear") -> dict[str, torch.Tensor]:
        """Pixels (B, K, P, 2) (slot k's points in row k) -> "feat" [maps, rgb, own of slot k]
        (B, K, P, channels), "depth" (B, K, P), "inside" (B, K, P) bool."""
        b, k, p = uv.shape[:3]
        h, w = self.image_size
        grid = (uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1  # pixel centres at integers

        def sample(x: torch.Tensor, g: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
            return F.grid_sample(x, g[:, :, None], mode=mode, align_corners=False)[..., 0].transpose(1, 2)

        flat = grid.flatten(1, 2)  # (B, K*P, 2)
        maps = sample(self.maps, flat)
        rgb = sample(self.rgb, flat)
        depth = sample(self.depth, flat, depth_mode)[..., 0]
        own = sample(self.own.flatten(0, 1)[:, None], grid.flatten(0, 1))  # each slot its own map
        feat = torch.cat([maps, rgb], -1).unflatten(1, (k, p))
        inside = (grid.abs() <= 1).all(-1)
        return {
            "feat": torch.cat([feat, own.view(b, k, p, 1)], -1),
            "depth": depth.unflatten(1, (k, p)),
            "inside": inside,
        }


class ImageRead(nn.Module):
    """x (B*K, G, d), Gaussian centres (B, K, G, 3) and sizes (B, K, G) (detached), slot sizes r
    (B, K) -> what each Gaussian reads in view 0, (B*K, G, d)."""

    def __init__(self, d: int, channels: int):
        super().__init__()
        self.to_offsets = nn.Linear(d, N_POINTS * 2)
        self.to_weights = nn.Linear(d, N_POINTS)
        self.to_value = nn.Linear(channels + 2, d)  # + relative depth, valid
        angle = torch.arange(N_POINTS) * 2 * math.pi / N_POINTS
        with torch.no_grad():  # a ring at first: points that start equal would stay equal
            self.to_offsets.weight.zero_()
            self.to_offsets.bias.copy_(OFFSET_INIT * torch.stack([angle.cos(), angle.sin()], -1).flatten())
            self.to_weights.weight.zero_()
            self.to_weights.bias.zero_()

    def forward(self, x: torch.Tensor, mu: torch.Tensor, size: torch.Tensor, r: torch.Tensor, view: View) -> torch.Tensor:
        b, k, g = mu.shape[:3]
        uv, z = view.project(mu.flatten(1, 2))  # (B, K*G, 2), (B, K*G)
        uv, z = uv.view(b, k, g, 2), z.view(b, k, g)
        # Offsets in units of the Gaussian's size projected at its depth (pixels).
        size_pix = view.frame.intrinsics[:, None, None, 0, 0] * size / z.clamp_min(MIN_DEPTH)
        offsets = self.to_offsets(x).view(b, k, g, N_POINTS, 2)
        points = uv[..., None, :] + offsets * size_pix[..., None, None]  # (B, K, G, M, 2)
        seen = view.read(points.flatten(2, 3))
        feat, depth = seen["feat"].unflatten(2, (g, N_POINTS)), seen["depth"].unflatten(2, (g, N_POINTS))
        valid = seen["inside"].unflatten(2, (g, N_POINTS)) & (z[..., None] > MIN_DEPTH)
        # Behind (> 0) or in front of (< 0) the surface the depth map sees there, in slot sizes.
        rel = torch.tanh((z[..., None] - depth) / r[..., None, None])
        values = torch.cat([feat, rel[..., None], torch.ones_like(rel[..., None])], -1) * valid[..., None]

        own = feat[..., -1]
        logits = self.to_weights(x).view(b, k, g, N_POINTS) + own.clamp_min(OWN_FLOOR).log()
        weights = logits.masked_fill(~valid, MASKED).softmax(-1) * valid  # all invalid: 0
        return self.to_value((weights[..., None] * values).sum(-2)).flatten(0, 1)
