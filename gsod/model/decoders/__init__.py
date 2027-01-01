"""Decoders: ``ObjectDecoder`` / ``BackgroundDecoder`` (Gaussians), both reading view 0's ``ImageMaps``."""

from __future__ import annotations

from gsod.model.decoders.background import BackgroundDecoder
from gsod.model.decoders.maps import ImageMaps
from gsod.model.decoders.objects import ObjectDecoder, core_weights

__all__ = ["BackgroundDecoder", "ImageMaps", "ObjectDecoder", "core_weights"]
