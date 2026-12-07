"""Decoders: ``ObjectDecoder`` / ``BackgroundDecoder`` / ``SplatterDecoder`` (Gaussians)."""

from __future__ import annotations

from gsod.model.decoders.background import BackgroundDecoder
from gsod.model.decoders.objects import ObjectDecoder
from gsod.model.decoders.splatter import SplatterDecoder

__all__ = ["ObjectDecoder", "BackgroundDecoder", "SplatterDecoder"]
