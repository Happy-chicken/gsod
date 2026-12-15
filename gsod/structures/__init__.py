"""What crosses package boundaries: Gaussians, the Cameras they are splatted into, view 0's SceneFrame, the slots'
ObjectBox."""

from gsod.structures.boxes import ObjectBox
from gsod.structures.cameras import Cameras
from gsod.structures.frame import SceneFrame
from gsod.structures.gaussians import Gaussians

__all__ = ["Cameras", "Gaussians", "ObjectBox", "SceneFrame"]
