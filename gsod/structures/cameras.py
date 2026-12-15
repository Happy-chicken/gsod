"""The cameras a batch is rendered into."""

from __future__ import annotations

from typing import NamedTuple

import torch


class Cameras(NamedTuple):
    """cam2world (..., V, 4, 4), K (..., V, 3, 3) in pixels of the (H, W) images, the near plane."""

    cam2world: torch.Tensor
    intrinsics: torch.Tensor
    image_size: tuple[int, int]
    near: float

    def first(self, n: int) -> Cameras:
        """-> the first n views."""
        return self._replace(cam2world=self.cam2world[..., :n, :, :], intrinsics=self.intrinsics[..., :n, :, :])
