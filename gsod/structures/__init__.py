"""What crosses package boundaries: Gaussians, the Cameras they are splatted into, view 0's SceneFrame and View0,
the slots' ObjectBox."""

from gsod.structures.boxes import ObjectBox
from gsod.structures.cameras import Cameras
from gsod.structures.frame import SceneFrame
from gsod.structures.gaussians import Gaussians
from gsod.structures.view import View0

__all__ = ["Cameras", "Gaussians", "ObjectBox", "SceneFrame", "View0"]
