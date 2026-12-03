"""View-0 depth: pretrained Depth Anything V2 (frozen) -> relative inverse depth, aligned to metric
scene-frame depth on the floor (the floor z = 0 and the camera are known, so every floor pixel's
depth is known: a weighted, robust 2-parameter fit maps the network's output onto it).

Depth Anything V2 has no hubconf, so it is read from the torch.hub cache like DINOv2 is:

    <torch.hub.get_dir()>/Depth-Anything-V2/                       (git clone of its repository)
    <torch.hub.get_dir()>/checkpoints/depth_anything_v2_vits.pth   (its Small checkpoint)

Prepare once on a machine with network access:

    git clone https://github.com/DepthAnything/Depth-Anything-V2 "$(python -c 'import torch; print(torch.hub.get_dir())')/Depth-Anything-V2"
    wget -P "$(python -c 'import torch; print(torch.hub.get_dir())')/checkpoints" \
        https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from gsod.utils.geometry import SceneFrame, camera_directions

REPO_DIR = "Depth-Anything-V2"
CHECKPOINT = "checkpoints/depth_anything_v2_vits.pth"
VITS = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
INPUT = 252  # a multiple of its patch (14); ~2x the 128 px images (it was trained at 518: slower, no sharper here)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet
# Floor fit: IRLS iterations (Cauchy weights; walls and objects in the background are outliers).
FIT_ITERS = 5
MIN_INV_DEPTH = 1e-3  # depth at most 1000 R


def _stub_if_missing(name: str, **attrs) -> None:
    """Its dpt.py imports cv2 / torchvision only for its numpy inference path, unused here."""
    try:
        __import__(name)
    except ImportError:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


def _load_model() -> nn.Module:
    hub = Path(torch.hub.get_dir())
    repo, checkpoint = hub / REPO_DIR, hub / CHECKPOINT
    if not (repo / "depth_anything_v2" / "dpt.py").is_file() or not checkpoint.is_file():
        raise FileNotFoundError(
            f"Depth Anything V2 not in the torch.hub cache: need {repo} and {checkpoint} "
            "(see gsod/model/encoders/depth.py)"
        )
    _stub_if_missing("cv2", INTER_AREA=3, INTER_CUBIC=2, INTER_NEAREST=0)
    if "torchvision" not in sys.modules:
        try:
            import torchvision.transforms  # noqa: F401
        except ImportError:
            _stub_if_missing("torchvision")
            sys.modules["torchvision.transforms"] = types.ModuleType("torchvision.transforms")
            sys.modules["torchvision.transforms"].Compose = list
    sys.path.insert(0, str(repo))
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    finally:
        sys.path.remove(str(repo))
    model = DepthAnythingV2(**VITS)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model


class DepthEncoder(nn.Module):
    """B x 3 x H x W image in [0, 1] -> B x 1 x H x W relative inverse depth (affine-invariant)."""

    def __init__(self):
        super().__init__()
        self.net = _load_model().eval().requires_grad_(False)

    def train(self, mode: bool = True) -> DepthEncoder:
        super().train(mode)
        self.net.eval()  # frozen: always eval
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images, size=INPUT, mode="bilinear", align_corners=False, antialias=True)
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            disparity = self.net(x)[:, None].float()  # (B, 1, INPUT, INPUT)
        return F.interpolate(disparity, size=images.shape[-2:], mode="bilinear", align_corners=False)


def align_to_floor(
    disparity: torch.Tensor, floor_weight: torch.Tensor, frame: SceneFrame, image_size: tuple[int, int]
) -> torch.Tensor:
    """Relative inverse depth (B, 1, H, W), floor weights (B, h, w) (the background slot's
    attention), view 0's SceneFrames -> camera depth (B, 1, H, W) in scene units: inv = a d + b fitted
    on the floor pixels (weighted, robust), one (a, b) per scene."""
    with torch.no_grad():
        h, w = floor_weight.shape[-2:]
        height, width = image_size
        # Pixel centres of the (h, w) grid, in image pixels (centres at integers).
        v = (torch.arange(h, device=disparity.device, dtype=disparity.dtype) + 0.5) * height / h - 0.5
        u = (torch.arange(w, device=disparity.device, dtype=disparity.dtype) + 0.5) * width / w - 0.5
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        rays = camera_directions(torch.stack([uu, vv], -1).reshape(-1, 2), frame.intrinsics)  # z_cam = 1
        down = (rays @ frame.rot.mT)[..., 2]  # (B, h*w): how the ray climbs per unit camera depth
        hits = down < -1e-6
        inv_floor = torch.where(hits, -down / frame.origin[:, None, 2], torch.zeros_like(down))

        d = F.interpolate(disparity, size=(h, w), mode="area").flatten(1)  # (B, h*w)
        weight = floor_weight.flatten(1) * hits
        robust = torch.ones_like(weight)
        a = b = None
        for _ in range(FIT_ITERS):
            wt = weight * robust
            # Weighted least squares of inv_floor ~ a d + b.
            sw, sd, sy = wt.sum(-1), (wt * d).sum(-1), (wt * inv_floor).sum(-1)
            sdd, sdy = (wt * d * d).sum(-1), (wt * d * inv_floor).sum(-1)
            det = (sw * sdd - sd * sd).clamp_min(1e-12)
            a = (sw * sdy - sd * sy) / det
            b = (sdd * sy - sd * sdy) / det
            r = a[:, None] * d + b[:, None] - inv_floor
            scale = ((weight * r * r).sum(-1) / weight.sum(-1).clamp_min(1e-12)).sqrt().clamp_min(1e-6)
            robust = 1.0 / (1.0 + (r / scale[:, None]) ** 2)
        inv = a[:, None, None, None] * disparity + b[:, None, None, None]
        return 1.0 / inv.clamp_min(MIN_INV_DEPTH)
