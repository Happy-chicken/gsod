"""What the object decoder reads of view 0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated as Shaped

from torch import Tensor

from gsod.structures.frame import SceneFrame


@dataclass
class View0:
    """image, its pixel features (H/4), the object slots' attention, its SceneFrames."""

    image: Shaped[Tensor, "B 3 H W"]
    features: Shaped[Tensor, "B C h w"]
    attn: Shaped[Tensor, "B K s s"]
    frame: SceneFrame
