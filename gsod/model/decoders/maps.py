"""The decoders' input: the maps over view 0, built once by the model."""

from __future__ import annotations

from typing import NamedTuple

import torch


class ImageMaps(NamedTuple):
    """View 0's token colours (B, N, 3), every slot's attention over the tokens (B, K, N), slot 0 the background."""

    colours: torch.Tensor
    attn: torch.Tensor
