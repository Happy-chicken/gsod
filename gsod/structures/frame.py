"""View 0's scene frame (built by utils/geometry.scene_frame)."""

from __future__ import annotations

from typing import NamedTuple

import torch


class SceneFrame(NamedTuple):
    """yaw, centre c, scale R in the world; origin, rot: view 0's camera in
    the frame; intrinsics: its K. Fields may have a leading batch dim (one frame per scene)."""

    yaw: torch.Tensor
    centre: torch.Tensor
    scale: torch.Tensor
    origin: torch.Tensor
    rot: torch.Tensor
    intrinsics: torch.Tensor
