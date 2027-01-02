"""Decoders: ``ObjectDecoder`` (reading view 0's ``ImageMaps``) / ``BackgroundDecoder``, slots -> Gaussians."""

from __future__ import annotations

from gsod.model.decoders.background import BackgroundDecoder
from gsod.model.decoders.maps import ImageMaps
from gsod.model.decoders.objects import ObjectDecoder

__all__ = ["BackgroundDecoder", "ImageMaps", "ObjectDecoder"]
