"""TensorFields: a dataclass whose fields are tensors (or None), mapped field by field."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields

import torch


class TensorFields:
    """Mixin for dataclasses of tensors."""

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]):
        """fn on every field there is (None kept) -> the same type."""
        return type(self)(**{f.name: None if (v := getattr(self, f.name)) is None else fn(v) for f in fields(self)})
