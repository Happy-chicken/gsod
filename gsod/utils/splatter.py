"""gsplat (https://github.com/nerfstudio-project/gsplat, >= 1.5.3 for batches of
scenes): Gaussians -> rgb, alpha, depth in all views, any leading batch dims."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated as Shaped

import torch
from torch import Tensor

from gsod.structures import Gaussians

FAR = 100.0
EPS2D = 0.3


@dataclass
class Splatted:
    """rgb, depth (premultiplied by alpha), alpha; leading dims as the cameras'."""

    rgb: Shaped[Tensor, "... V 3 H W"]
    depth: Shaped[Tensor, "... V 1 H W"]
    alpha: Shaped[Tensor, "... V 1 H W"]


@dataclass
class SplattedFeatures:
    """features, alpha; leading dims as the cameras'."""

    features: Shaped[Tensor, "... V D H W"]
    alpha: Shaped[Tensor, "... V 1 H W"]


def splat(
    gaussians: Gaussians,
    cam2world: Shaped[Tensor, "... V 4 4"],
    image_size: tuple[int, int],
    intrinsics: Shaped[Tensor, "... V 3 3"],
    near: float,
) -> Splatted:
    """Gaussians (leading dims ..., N) seen from cam2world with K -> their colours, depth and alpha."""
    colors, sh_degree = gaussians.sh_coefficients()
    rendered, alpha = _rasterize(gaussians, cam2world, image_size, intrinsics, near, colors, sh_degree, "RGB+D")
    return Splatted(rgb=rendered[..., :3, :, :], depth=rendered[..., 3:4, :, :], alpha=alpha)


def splat_features(
    gaussians: Gaussians,
    cam2world: Shaped[Tensor, "... V 4 4"],
    image_size: tuple[int, int],
    intrinsics: Shaped[Tensor, "... V 3 3"],
    near: float,
    features: Shaped[Tensor, "... N D"],
) -> SplattedFeatures:
    """As splat, with features in place of colours -> them blended, and alpha."""
    rendered, alpha = _rasterize(
        gaussians, cam2world, image_size, intrinsics, near, features.float().contiguous(), None, "RGB"
    )
    return SplattedFeatures(features=rendered, alpha=alpha)


def _rasterize(
    gaussians, cam2world, image_size, intrinsics, near, colors, sh_degree, mode
) -> tuple[Shaped[Tensor, "... V C H W"], Shaped[Tensor, "... V 1 H W"]]:
    """gsplat's rasterization -> rendered channels, alpha."""
    if not gaussians.mu.is_cuda:
        raise RuntimeError("splat needs CUDA tensors; this project requires CUDA")

    from gsplat import rasterization

    h, w = image_size
    device = gaussians.mu.device
    mu = gaussians.mu.float().contiguous()
    scale = gaussians.scale.float().contiguous()
    quat = gaussians.quat.float().contiguous()
    opacity = gaussians.opacity.float().contiguous()

    # gsplat takes OpenCV world-to-camera matrices.
    cam2world = cam2world.to(device=device)
    viewmats = torch.linalg.inv(cam2world.double()).float().contiguous()
    Ks = intrinsics.to(device=device, dtype=torch.float32).expand(*viewmats.shape[:-2], 3, 3).clone()
    Ks[..., :2, 2] += 0.5  # gsplat's pixel centres at +0.5, the dataset's at integers

    rendered, alpha, _ = rasterization(
        means=mu,
        quats=quat,
        scales=scale,
        opacities=opacity,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=w,
        height=h,
        near_plane=near,
        far_plane=FAR,
        radius_clip=0.0,
        eps2d=EPS2D,
        sh_degree=sh_degree,
        packed=False,
        render_mode=mode,
        rasterize_mode="classic",
        camera_model="pinhole",
    )

    return rendered.movedim(-1, -3), alpha.movedim(-1, -3)

