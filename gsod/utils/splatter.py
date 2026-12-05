"""gsplat (https://github.com/nerfstudio-project/gsplat, >= 1.5.3 for batches of
scenes), 2D Gaussians (2DGS: flat discs, the third scale ignored): Gaussians -> rgb, alpha,
depth, normals in all views, any leading batch dims."""

from __future__ import annotations

import torch

# Degree-0 real SH constant (gsplat / 3DGS).
SH_C0 = 0.28209479177387814
FAR = 100.0
EPS2D = 0.3


def splat(
    gaussians: dict[str, torch.Tensor],
    cam2world: torch.Tensor,
    image_size: tuple[int, int],
    intrinsics: torch.Tensor,
    near: float,
    features: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Gaussians (..., N, .), cam2world and K (..., V, 4, 4 / 3, 3) -> (..., V, C, H, W)
    "rgb", "depth" (expected, along the optical axis), "normal" (world, the discs' normals turned
    towards the camera and blended: length alpha), "alpha"; with features (..., N, D) instead of
    colours: "features" (..., V, D, H, W), "alpha"."""
    if not gaussians["mu"].is_cuda:
        raise RuntimeError("splat needs CUDA tensors; this project requires CUDA")

    from gsplat import rasterization_2dgs

    h, w = image_size
    device = gaussians["mu"].device
    mu = gaussians["mu"].float().contiguous()
    scale = gaussians["scale"].float().contiguous()
    quat = gaussians["quat"].float().contiguous()
    opacity = gaussians["opacity"].float().contiguous()
    if features is None:
        colors, sh_degree = sh_coefficients(gaussians)
    else:
        colors, sh_degree = features.float().contiguous(), None

    # gsplat takes OpenCV world-to-camera matrices.
    cam2world = cam2world.to(device=device)
    viewmats = torch.linalg.inv(cam2world.double()).float().contiguous()
    Ks = intrinsics.to(device=device, dtype=torch.float32).expand(*viewmats.shape[:-2], 3, 3).clone()
    Ks[..., :2, 2] += 0.5  # gsplat's pixel centres at +0.5, the dataset's at integers
    if sh_degree is None:  # rasterization_2dgs takes plain colours per view only: (..., V, N, D)
        colors = colors[..., None, :, :].expand(*viewmats.shape[:-2], *colors.shape[-2:]).contiguous()

    rendered, alpha, normal, *_ = rasterization_2dgs(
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
        render_mode="RGB+ED" if features is None else "RGB",
    )

    rendered, alpha, normal = rendered.movedim(-1, -3), alpha.movedim(-1, -3), normal.movedim(-1, -3)
    if features is not None:
        return {"features": rendered, "alpha": alpha}
    return {"rgb": rendered[..., :3, :, :], "depth": rendered[..., 3:4, :, :], "normal": normal, "alpha": alpha}


def sh_coefficients(gaussians: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int | None]:
    """gsplat colours: "rgb" (..., N, 3), or with "sh1" SH coefficients (..., N, 4, 3)."""
    rgb = gaussians["rgb"].float()
    if "sh1" not in gaussians:
        return rgb.contiguous(), None
    dc = (rgb - 0.5) / SH_C0
    return torch.cat([dc[..., None, :], gaussians["sh1"].float()], -2).contiguous(), 1
