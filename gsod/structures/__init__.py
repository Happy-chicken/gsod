"""Data structures: what the algorithms pass around, no algorithms.

Tensor shapes are in the annotations (Shaped[Tensor, "..."]): B scenes, V views, K slots (BK: B*K flattened),
G Gaussians per slot, N / M points, H W image, s token grid side, C / D / d channels; "..." any leading dims."""

from gsod.structures.boxes import ObjectBox
from gsod.structures.frame import SceneFrame
from gsod.structures.gaussians import Gaussians
from gsod.structures.outputs import Boxes, ModelOutput, Render
from gsod.structures.view import View0

__all__ = ["Boxes", "Gaussians", "ModelOutput", "ObjectBox", "Render", "SceneFrame", "View0"]
