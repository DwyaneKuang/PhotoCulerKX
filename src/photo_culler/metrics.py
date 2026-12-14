"""Perceptual blur metrics (Crete et al.) and orthogonal environment indicators."""

from __future__ import annotations

import cv2
import numpy as np

from .config import CullerConfig


def compute_crete_blur_score(gray_roi: np.ndarray | None, kernel_size: int = 9) -> float:
    """Compute Crete no-reference perceptual blur score in [0.0, 1.0] (0 = sharpest, 1 = most blurry)."""
    if gray_roi is None or gray_roi.size == 0:
        return 1.0
    h, w = gray_roi.shape[:2]
    if h < kernel_size or w < kernel_size:
        return 1.0

    img_f = gray_roi.astype(np.float32)

    # Horizontal axis: (kernel_size, 1) box blur and horizontal first-order gradient
    blur_h = cv2.blur(img_f, (kernel_size, 1))
    diff_img_h = np.abs(img_f[:, 1:] - img_f[:, :-1])
    diff_blur_h = np.abs(blur_h[:, 1:] - blur_h[:, :-1])
    var_h = np.maximum(0.0, diff_img_h - diff_blur_h)
    sum_img_h = float(np.sum(diff_img_h))

    # Vertical axis: (1, kernel_size) box blur and vertical first-order gradient
    blur_v = cv2.blur(img_f, (1, kernel_size))
    diff_img_v = np.abs(img_f[1:, :] - img_f[:-1, :])
    diff_blur_v = np.abs(blur_v[1:, :] - blur_v[:-1, :])
    var_v = np.maximum(0.0, diff_img_v - diff_blur_v)
    sum_img_v = float(np.sum(diff_img_v))

    ratios: list[float] = []
    if sum_img_h > 1e-6:
        ratios.append(1.0 - float(np.sum(var_h)) / sum_img_h)
    if sum_img_v > 1e-6:
        ratios.append(1.0 - float(np.sum(var_v)) / sum_img_v)

    if not ratios:
        return 1.0
    return float(np.clip(max(ratios), 0.0, 1.0))


def compute_sorted_crete_grid(
    gray_img: np.ndarray | None,
    grid: int = 8,
    kernel_size: int = 9,
) -> np.ndarray:
    """Compute sorted ascending 1D array of Crete blur scores across a grid x grid mesh."""
    if gray_img is None or gray_img.size == 0:
        return np.array([1.0], dtype=np.float32)
    h, w = gray_img.shape[:2]
    step_y = max(1, h // grid)
    step_x = max(1, w // grid)
    scores: list[float] = []
    for y in range(0, h - step_y + 1, step_y):
        for x in range(0, w - step_x + 1, step_x):
            patch = gray_img[y:y + step_y, x:x + step_x]
            if patch.size > 0:
                scores.append(compute_crete_blur_score(patch, kernel_size=kernel_size))
    if not scores:
        return np.array(
            [compute_crete_blur_score(gray_img, kernel_size=kernel_size)],
            dtype=np.float32,
        )
    scores.sort()
    return np.array(scores, dtype=np.float32)


def mean_top_ratio_from_sorted_grid(
    sorted_scores: np.ndarray | list[float],
    top_ratio: float = 0.20,
) -> float:
    """Compute mean of the sharpest top_ratio entries from a pre-sorted ascending Crete grid array."""
    n = len(sorted_scores)
    if n == 0:
        return 1.0
    k = max(1, int(round(n * top_ratio)))
    return float(np.mean(sorted_scores[:k]))


def top_percent_crete_blur(
    gray_img: np.ndarray | None,
    top_ratio: float = 0.20,
    grid: int = 8,
    kernel_size: int = 9,
) -> float:
    """Split image into a grid x grid mesh and return the mean Crete blur of the sharpest top_ratio patches."""
    sorted_scores = compute_sorted_crete_grid(gray_img, grid=grid, kernel_size=kernel_size)
    return mean_top_ratio_from_sorted_grid(sorted_scores, top_ratio=top_ratio)


def compute_gray_histogram(gray: np.ndarray) -> np.ndarray:
    """Compute 256-bin uint8 grayscale pixel histogram for threshold-free exposure recalculation."""
    return np.bincount(gray.ravel(), minlength=256).astype(np.int64)


def exposure_metrics_from_histogram(
    gray_hist: np.ndarray,
    overexposed_pixel_value: int = 250,
) -> tuple[float, float]:
    """Recompute exact (mean_brightness, overexposed_ratio) from a cached 256-bin grayscale histogram."""
    total = int(np.sum(gray_hist))
    if total <= 0:
        return 0.0, 0.0
    bins = np.arange(256, dtype=np.float64)
    mean_brightness = float(np.dot(bins, gray_hist) / total)
    if overexposed_pixel_value < 0:
        over_ratio = 1.0
    elif overexposed_pixel_value >= 255:
        over_ratio = 0.0
    else:
        over_ratio = float(np.sum(gray_hist[overexposed_pixel_value + 1:]) / total)
    return mean_brightness, over_ratio


def compute_exposure_metrics(
    gray: np.ndarray,
    overexposed_pixel_value: int = 250,
) -> tuple[float, float]:
    """Compute mean luminance (0-255) and fraction of clipped highlight pixels."""
    mean_brightness = float(np.mean(gray))
    overexposed_ratio = float(np.mean(gray > overexposed_pixel_value))
    return mean_brightness, overexposed_ratio


def evaluate_environment_flags(
    mean_brightness: float,
    overexposed_ratio: float,
    iso: int | None,
    exposure_time: float | None,
    cfg: CullerConfig | None = None,
) -> tuple[bool, bool]:
    """Determine orthogonal `is_low_light` and `is_long_exposure` flags for a shot."""
    cfg = cfg or CullerConfig()
    is_low_light = bool(
        (
            mean_brightness < cfg.night_brightness_threshold
            and overexposed_ratio < cfg.night_max_overexposed_ratio
        )
        or (iso is not None and iso >= cfg.night_iso_threshold)
    )
    is_long_exposure = bool(
        exposure_time is not None and exposure_time >= cfg.long_exposure_min_sec
    )
    return is_low_light, is_long_exposure
