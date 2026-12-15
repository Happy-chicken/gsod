"""View 0 as the decoders read it: built once by the model, handed to both decoders."""

from __future__ import annotations

from typing import NamedTuple

import torch

from gsod.structures.frame import SceneFrame


class View0(NamedTuple):
    """image (B, 3, H, W), its pixel features (B, C, H/4, W/4), token colours (B, N, 3), every slot's
    attention (B, K, N) (slot 0 the background), its SceneFrames."""

    image: torch.Tensor
    features: torch.Tensor
    colours: torch.Tensor
    attn: torch.Tensor
    frame: SceneFrame
