"""Data structures: what the algorithms pass around, no algorithms."""

from gsod.structures.boxes import ObjectBox
from gsod.structures.frame import SceneFrame
from gsod.structures.gaussians import Gaussians
from gsod.structures.outputs import ModelOutput, Render
from gsod.structures.view import View0

__all__ = ["Gaussians", "ModelOutput", "ObjectBox", "Render", "SceneFrame", "View0"]
