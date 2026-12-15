"""Decoders: ``ObjectDecoder`` / ``BackgroundDecoder`` (Gaussians), both reading ``View0``."""

from __future__ import annotations

from gsod.model.decoders.background import BackgroundDecoder
from gsod.model.decoders.objects import ObjectDecoder
from gsod.model.decoders.view import View0

__all__ = ["BackgroundDecoder", "ObjectDecoder", "View0"]
