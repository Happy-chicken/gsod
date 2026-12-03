"""Decoders: ``ObjectDecoder`` (with its ``PixelLifter``) / ``BackgroundDecoder`` (Gaussians)."""

from __future__ import annotations

from gsod.model.decoders.background import BackgroundDecoder
from gsod.model.decoders.lifter import PixelLifter
from gsod.model.decoders.objects import ObjectDecoder

__all__ = ["ObjectDecoder", "PixelLifter", "BackgroundDecoder"]
