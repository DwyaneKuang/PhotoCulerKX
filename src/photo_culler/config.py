"""Configuration schema and domain constants for Smart Photo Culler."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

SCENE_PORTRAIT = "portrait"
SCENE_WILDLIFE = "wildlife"
SCENE_LANDSCAPE = "landscape"
SCENE_ARCHITECTURE = "architecture"
ALL_SCENES = (
    SCENE_PORTRAIT,
    SCENE_WILDLIFE,
    SCENE_LANDSCAPE,
    SCENE_ARCHITECTURE,
)

RAW_EXTS = {
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".raf",
    ".orf",
    ".rw2",
    ".dng",
    ".pef",
    ".srw",
}
JPG_EXTS = {".jpg", ".jpeg"}

# COCO animal class IDs (person detection is intentionally excluded):
# 14:bird, 15:cat, 16:dog, 17:horse, 18:sheep, 19:cow, 20:elephant, 21:bear, 22:zebra, 23:giraffe
ALL_ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
# Excludes 15:cat and 16:dog to avoid street pets triggering wildlife rescue in architecture/landscape shots
WILDLIFE_RESCUE_CLASSES = {14, 17, 18, 19, 20, 21, 22, 23}


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class CullerConfig:
    """Centralized configuration for all clustering, detection, quality, and rating stages."""

    # Output, caching, & sidecar behavior
    write_finder_tags: bool = True
    overwrite_xmp: bool = True
    weights_dir: str | None = None
    enable_cache: bool = True
    cache_dir: str | None = None
    clip_batch_size: int = 16
    io_workers: int = 4

    # Burst clustering thresholds
    burst_hash_threshold: int = 8
    burst_time_window_sec: float = 10.0
    telephoto_burst_eq_focal_mm: float = 200.0
    telephoto_burst_max_shutter_sec: float = 0.002
    telephoto_burst_hash_delta: int = 2
    min_burst_hash_threshold: int = 4

    # Sensor crop factor & super-telephoto YOLO wildlife rescue
    aps_c_crop_factor: float = 1.5
    telephoto_rescue_eq_focal_mm: float = 400.0
    yolo_imgsz: int = 1024
    yolo_conf: float = 0.25
    yolo_min_area_ratio: float = 0.0005
    yolo_rescue_max_area_ratio: float = 0.04

    # Orthogonal environment modifiers
    night_brightness_threshold: float = 65.0
    night_max_overexposed_ratio: float = 0.05
    night_iso_threshold: int = 3200
    long_exposure_min_sec: float = 0.5
    overexposed_pixel_value: int = 250

    # Crete perceptual blur & quality rejection thresholds
    crete_kernel_size: int = 9
    crete_grid_size: int = 8
    sunglasses_prob_threshold: float = 0.40
    blink_prob_threshold: float = 0.65
    portrait_face_blur_limit: float = 0.55
    portrait_no_face_blur_limit: float = 0.35
    wildlife_box_blur_limit: float = 0.45
    wildlife_grid_blur_limit: float = 0.35
    day_scene_blur_limit: float = 0.28
    night_scene_blur_limit: float = 0.42

    # Highlight overexposure rejection & soft-penalty parameters
    landscape_reject_overexposed: float = 0.25
    landscape_penalty_overexposed: float = 0.12
    landscape_penalty_slope: float = 3.0
    architecture_reject_overexposed: float = 0.45
    architecture_penalty_overexposed: float = 0.15
    architecture_penalty_slope: float = 2.5
    architecture_penalty_cap: float = 0.8

    # Score normalization & CLIP uncertainty penalty
    aes_norm_min: float = 3.8
    aes_norm_span: float = 2.2
    sharp_norm_max_blur: float = 0.38
    sharp_norm_span: float = 0.24
    portrait_face_norm_max_blur: float = 0.55
    portrait_face_norm_span: float = 0.32
    portrait_no_face_sharp_discount: float = 0.65
    wildlife_no_box_sharp_discount: float = 0.60
    night_sharp_norm_max_blur: float = 0.50
    night_sharp_norm_span: float = 0.28
    clip_confident_prob: float = 0.55
    clip_confident_margin: float = 0.18
    clip_low_prob_weight: float = 2.5
    clip_low_margin_weight: float = 3.0
    clip_penalty_cap: float = 1.5

    # Star-rating calibration thresholds
    wildlife_min_star5_score: float = 4.5
    wildlife_star5_percentile: float = 50.0
    day_star5_percentile: float = 75.0
    night_star5_percentile: float = 60.0
    default_star5_fallback_score: float = 6.0

    def resolved_weights_dir(self) -> str:
        """Resolve directory used to store/load model weight files."""
        if self.weights_dir:
            path = os.path.abspath(os.path.expanduser(self.weights_dir))
        else:
            path = str(_default_project_root())
        os.makedirs(path, exist_ok=True)
        return path

    def resolved_cache_dir(self) -> str:
        """Resolve directory used to store persistent feature caches."""
        if self.cache_dir:
            path = os.path.abspath(os.path.expanduser(self.cache_dir))
        else:
            path = str(_default_project_root() / ".cache")
        os.makedirs(path, exist_ok=True)
        return path

    @classmethod
    def from_yaml(cls, yaml_path: str | os.PathLike[str] | None = None) -> CullerConfig:
        """Load configuration from a YAML file, overriding default dataclass fields."""
        if yaml_path is None:
            default_candidate = _default_project_root() / "configs" / "default.yaml"
            if not default_candidate.is_file():
                return cls()
            yaml_path = default_candidate

        with open(yaml_path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}")

        valid_names = {fld.name for fld in fields(cls)}
        unknown = sorted(set(raw.keys()) - valid_names)
        if unknown:
            raise ValueError(f"Unknown configuration keys in {yaml_path}: {', '.join(unknown)}")

        return cls(**raw)
