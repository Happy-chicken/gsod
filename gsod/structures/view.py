"""What the object decoder reads of view 0."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gsod.structures.frame import SceneFrame


@dataclass
class View0:
    """image (B, 3, H, W), its pixel features (B, C, H', W'), the object slots' attention (B, K, s, s),
    its SceneFrames."""

    image: torch.Tensor
    features: torch.Tensor
    attn: torch.Tensor
    frame: SceneFrame
