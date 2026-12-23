"""gsplat (https://github.com/nerfstudio-project/gsplat, >= 1.5.3 for batches of
scenes): Gaussians -> their colours (or any features) and alpha in all views, any leading batch dims."""

from __future__ import annotations

import torch

from gsod.structures import Cameras, Gaussians

FAR = 100.0
EPS2D = 0.3


def view_colours(gaussians: Gaussians, cams: Cameras) -> torch.Tensor:
    """Gaussians (..., N, .), cameras (..., V views) -> each one's colour seen from each view (..., V, N, 3)."""
    from gsplat import spherical_harmonics

    n_views = cams.cam2world.shape[-3]
    if gaussians.sh1 is None:
        rgb = gaussians.rgb.float()
        return rgb[..., None, :, :].expand(*rgb.shape[:-2], n_views, -1, -1)
    coefficients = gaussians.sh_coefficients()  # (..., N, 4, 3)
    coefficients = coefficients[..., None, :, :, :].expand(*coefficients.shape[:-3], n_views, -1, -1, -1)
    dirs = gaussians.mu.float()[..., None, :, :] - cams.origin.float()[..., None, :]
    return (spherical_harmonics(1, dirs, coefficients) + 0.5).clamp_min(0.0)


def splat(
    gaussians: Gaussians, cams: Cameras, features: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussians (..., N, .), cameras (..., V views), features (..., N, D) or per view (..., V, N, D) in place of
    their colours if given -> the colours or features blended (..., V, 3 or D, H, W), alpha (..., V, 1, H, W)."""
    if not gaussians.mu.is_cuda:
        raise RuntimeError("splat needs CUDA tensors; this project requires CUDA")

    from gsplat import rasterization

    colors = view_colours(gaussians, cams) if features is None else features.float()
    h, w = cams.image_size
    device = gaussians.mu.device
    mu = gaussians.mu.float().contiguous()
    scale = gaussians.scale.float().contiguous()
    quat = gaussians.quat.float().contiguous()
    opacity = gaussians.opacity.float().contiguous()

    # gsplat takes OpenCV world-to-camera matrices.
    cam2world = cams.cam2world.to(device=device)
    viewmats = torch.linalg.inv(cam2world.double()).float().contiguous()
    Ks = cams.intrinsics.to(device=device, dtype=torch.float32).expand(*viewmats.shape[:-2], 3, 3).clone()
    Ks[..., :2, 2] += 0.5  # gsplat's pixel centres at +0.5, the dataset's at integers

    rendered, alpha, _ = rasterization(
        means=mu,
        quats=quat,
        scales=scale,
        opacities=opacity,
        colors=colors.contiguous(),
        viewmats=viewmats,
        Ks=Ks,
        width=w,
        height=h,
        near_plane=cams.near,
        far_plane=FAR,
        radius_clip=0.0,
        eps2d=EPS2D,
        packed=False,
        render_mode="RGB",
        rasterize_mode="classic",
        camera_model="pinhole",
    )

    return rendered.movedim(-1, -3), alpha.movedim(-1, -3)
