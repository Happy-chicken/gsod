"""The decoders' input: view 0's image and the maps over it, built once by the model."""

from __future__ import annotations

from typing import NamedTuple

import torch


class ImageMaps(NamedTuple):
    """View 0's image (B, 3, H, W), its pixel features (B, C, H/4, W/4), token colours (B, N, 3), every slot's
    attention over the tokens (B, K, N), slot 0 the background."""

    image: torch.Tensor
    features: torch.Tensor
    colours: torch.Tensor
    attn: torch.Tensor
