"""Smart Photo Culler: scene-aware AI photo culling pipeline."""

from .config import (
    ALL_SCENES,
    SCENE_ARCHITECTURE,
    SCENE_LANDSCAPE,
    SCENE_PORTRAIT,
    SCENE_WILDLIFE,
    CullerConfig,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALL_SCENES",
    "SCENE_PORTRAIT",
    "SCENE_WILDLIFE",
    "SCENE_LANDSCAPE",
    "SCENE_ARCHITECTURE",
    "CullerConfig",
]
