"""Fast, model-free unit tests for Smart Photo Culler core algorithms."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from photo_culler.cache import FeatureCache, compute_pair_fingerprint
from photo_culler.clustering import build_burst_clusters
from photo_culler.config import (
    SCENE_ARCHITECTURE,
    SCENE_LANDSCAPE,
    SCENE_PORTRAIT,
    SCENE_WILDLIFE,
    CullerConfig,
)
from photo_culler.metrics import (
    compute_crete_blur_score,
    compute_exposure_metrics,
    compute_gray_histogram,
    compute_sorted_crete_grid,
    evaluate_environment_flags,
    exposure_metrics_from_histogram,
)
from photo_culler.scoring import (
    assign_cluster_ratings,
    compute_clip_uncertainty_penalty,
    compute_scene_final_score,
    evaluate_shot_quality,
)


class DummyHash:
    """Lightweight perceptual hash stub supporting Hamming-like subtraction."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __sub__(self, other: DummyHash) -> int:
        return abs(self.value - other.value)


def _make_checkerboard(size: int = 128, block: int = 32) -> np.ndarray:
    """Generate a macroscopic high-contrast checkerboard larger than the Gaussian blur kernel."""
    coords = np.indices((size, size))
    board = ((coords[0] // block + coords[1] // block) % 2) * 220 + 15
    return board.astype(np.uint8)


def test_crete_blur_monotonicity_under_gaussian_blur() -> None:
    """Gaussian-blurred synthetic images must produce strictly higher Crete blur scores than sharp originals."""
    sharp_img = _make_checkerboard(size=128, block=32)
    mild_blur_img = cv2.GaussianBlur(sharp_img, (7, 7), 1.8)
    heavy_blur_img = cv2.GaussianBlur(sharp_img, (21, 21), 6.0)

    s_sharp = compute_crete_blur_score(sharp_img)
    s_mild = compute_crete_blur_score(mild_blur_img)
    s_heavy = compute_crete_blur_score(heavy_blur_img)

    assert 0.0 <= s_sharp < s_mild < s_heavy <= 1.0
    assert compute_crete_blur_score(np.zeros((4, 4), dtype=np.uint8)) == 1.0


def test_burst_clustering_merges_close_frames_and_splits_time_or_telephoto_gaps() -> None:
    """Verify chronological sorting, <=10s time window, and telephoto high-shutter adaptive hash threshold."""
    cfg = CullerConfig(burst_hash_threshold=8, burst_time_window_sec=10.0)
    items = [
        # Out-of-order input timestamps to verify chronological sorting
        {
            "stem": "DSCF0002",
            "timestamp": 1002.0,
            "eq_focal_mm": 50.0,
            "exposure_time": 0.01,
            "phash": DummyHash(7),  # diff=7 <= 8 and dt=2s <= 10s -> merges with DSCF0001
        },
        {
            "stem": "DSCF0001",
            "timestamp": 1000.0,
            "eq_focal_mm": 50.0,
            "exposure_time": 0.01,
            "phash": DummyHash(0),
        },
        {
            "stem": "DSCF0003",
            "timestamp": 1020.0,  # dt=18s > 10s -> new cluster despite identical hash
            "eq_focal_mm": 50.0,
            "exposure_time": 0.01,
            "phash": DummyHash(7),
        },
        {
            "stem": "DSCF0004",
            "timestamp": 1021.0,
            "eq_focal_mm": 300.0,  # >=200mm & 1/1000s -> tightened threshold = 6; diff=7 > 6 -> new cluster!
            "exposure_time": 0.001,
            "phash": DummyHash(14),
        },
    ]

    clusters = build_burst_clusters(items, cfg=cfg)
    grouped_stems = [[x["stem"] for x in grp] for grp in clusters]

    assert grouped_stems == [["DSCF0001", "DSCF0002"], ["DSCF0003"], ["DSCF0004"]]
    assert [grp[0]["cluster_id"] for grp in clusters] == [1, 2, 3]


def test_clip_uncertainty_penalty_and_wildlife_exemptions() -> None:
    """Uniform/ambiguous CLIP distributions incur a capped penalty while YOLO-confirmed wildlife is exempt."""
    cfg = CullerConfig()

    # Confident prediction: p1=0.80 >= 0.55 and margin=0.70 >= 0.18 -> no penalty
    p1_conf, pen_conf = compute_clip_uncertainty_penalty(
        [0.80, 0.10, 0.05, 0.05], SCENE_LANDSCAPE, cfg=cfg
    )
    assert p1_conf == 0.80 and pen_conf == 0.0

    # Uniform distribution [0.25, 0.25, 0.25, 0.25]:
    # low_prob = (0.55 - 0.25) * 2.5 = 0.75; low_margin = 0.18 * 3.0 = 0.54 -> 1.29
    p1_uni, pen_uni = compute_clip_uncertainty_penalty(
        [0.25, 0.25, 0.25, 0.25], SCENE_ARCHITECTURE, cfg=cfg
    )
    assert p1_uni == 0.25 and pen_uni == pytest.approx(1.29)

    # Exemption 1: Telephoto YOLO-rescued burst group member (even without its own box)
    _, pen_rescued = compute_clip_uncertainty_penalty(
        [0.25, 0.25, 0.25, 0.25],
        SCENE_WILDLIFE,
        is_telephoto_rescued=True,
        has_animal_box=False,
        cfg=cfg,
    )
    assert pen_rescued == 0.0

    # Exemption 2: CLIP-voted wildlife with detected YOLO animal box
    _, pen_boxed = compute_clip_uncertainty_penalty(
        [0.32, 0.35, 0.18, 0.15],
        SCENE_WILDLIFE,
        is_telephoto_rescued=False,
        has_animal_box=True,
        cfg=cfg,
    )
    assert pen_boxed == 0.0


def test_scene_final_score_across_genres_and_modifiers() -> None:
    """Verify genre weights, no-box/no-face discounts, low-light curve, penalties, and [0, 10] bounds."""
    cfg = CullerConfig()

    # Rejected shots always score 0.0
    assert (
        compute_scene_final_score(
            SCENE_LANDSCAPE, 5.5, 0.15, 0.0, 0.0, "landscape_blurry", cfg=cfg
        )
        == 0.0
    )

    # Portrait front-face vs no-face back-view balance (aes=4.9 -> norm_aes=0.5)
    s_front = compute_scene_final_score(
        SCENE_PORTRAIT, 4.9, 0.23, 0.0, 0.0, None, eye_state="open", cfg=cfg
    )
    s_back = compute_scene_final_score(
        SCENE_PORTRAIT, 4.9, 0.14, 0.0, 0.0, None, eye_state="no_face", cfg=cfg
    )
    assert s_front == pytest.approx(6.75)
    assert s_back == pytest.approx(5.30)
    assert s_front > s_back

    # Wildlife with animal box vs fallback grid discount (0.60x sharpness)
    s_wild_box = compute_scene_final_score(
        SCENE_WILDLIFE, 4.9, 0.14, 0.0, 0.0, None, has_animal_box=True, cfg=cfg
    )
    s_wild_nobox = compute_scene_final_score(
        SCENE_WILDLIFE, 4.9, 0.14, 0.0, 0.0, None, has_animal_box=False, cfg=cfg
    )
    assert s_wild_box == pytest.approx(7.25)
    assert s_wild_nobox == pytest.approx(5.45)

    # Low-light cave/night compensation vs daytime sharpness curve & highlight penalty floor
    s_day = compute_scene_final_score(
        SCENE_ARCHITECTURE, 4.9, 0.35, 0.0, 0.0, None, is_low_light=False, cfg=cfg
    )
    s_night = compute_scene_final_score(
        SCENE_ARCHITECTURE, 4.9, 0.35, 0.0, 0.0, None, is_low_light=True, cfg=cfg
    )
    assert s_night > s_day
    assert 0.0 <= s_day <= 10.0 and 0.0 <= s_night <= 10.0

    # Heavy highlight + CLIP penalties never drop below 0.0
    s_floor = compute_scene_final_score(
        SCENE_LANDSCAPE, 3.8, 0.38, 0.8, 1.5, None, is_low_light=False, cfg=cfg
    )
    assert s_floor == 0.0


def test_star_rating_calibration_and_default_yaml_config() -> None:
    """Verify default YAML config loading, environment flags, and dual-pool + wildlife star calibration."""
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = CullerConfig.from_yaml(yaml_path)
    assert cfg.night_iso_threshold == 3200
    assert cfg.wildlife_min_star5_score == 4.5

    low_light, long_exp = evaluate_environment_flags(
        mean_brightness=80.0,
        overexposed_ratio=0.01,
        iso=3200,
        exposure_time=0.8,
        cfg=cfg,
    )
    assert low_light is True and long_exp is True

    g_wild = [
        {"stem": "W1", "mode": SCENE_WILDLIFE, "is_low_light": False, "score": 4.2, "reject": None},
        {"stem": "W2", "mode": SCENE_WILDLIFE, "is_low_light": False, "score": 3.9, "reject": None},
    ]
    g_wild_high = [
        {"stem": "W3", "mode": SCENE_WILDLIFE, "is_low_light": False, "score": 5.6, "reject": None},
    ]
    summary = assign_cluster_ratings([g_wild, g_wild_high], cfg=cfg)
    assert summary["wildlife_top_threshold"] >= cfg.wildlife_min_star5_score
    assert g_wild[0]["rating"] == 4 and g_wild[1]["rating"] == 3
    assert g_wild_high[0]["rating"] == 5


def test_feature_cache_persistence_and_exact_cached_scoring(tmp_path: Path) -> None:
    """Cached histograms and Crete grids must persist cleanly and match direct cv_img scoring bit-for-bit."""
    dummy_jpg = tmp_path / "DSCF9001.JPG"
    dummy_jpg.write_bytes(b"synthetic_jpeg_bytes_v1")
    pair_info = {"raw": [], "jpg": [str(dummy_jpg)]}
    fp1 = compute_pair_fingerprint(pair_info)

    gray = _make_checkerboard(size=128, block=32)
    gray[:20, :] = 255  # Inject clipped highlight strip to exercise overexposure penalty
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    hist = compute_gray_histogram(gray)
    for thresh in (240, 250, 254):
        assert exposure_metrics_from_histogram(hist, thresh) == pytest.approx(
            compute_exposure_metrics(gray, thresh)
        )

    cfg = CullerConfig()
    entry = {
        "fingerprint": fp1,
        "crete_kernel_size": cfg.crete_kernel_size,
        "crete_grid_size": cfg.crete_grid_size,
        "phash_hex": "0000000000000000",
        "img_feat": np.ones(768, dtype=np.float32) / np.sqrt(768.0),
        "aes_score": 5.1,
        "gray_hist": hist,
        "global_blur_raw": compute_crete_blur_score(gray, kernel_size=cfg.crete_kernel_size),
        "grid_blur_raw": compute_sorted_crete_grid(
            gray, grid=cfg.crete_grid_size, kernel_size=cfg.crete_kernel_size
        ),
        "global_blur_lowlight": compute_crete_blur_score(
            denoised, kernel_size=cfg.crete_kernel_size
        ),
        "grid_blur_lowlight": compute_sorted_crete_grid(
            denoised, grid=cfg.crete_grid_size, kernel_size=cfg.crete_kernel_size
        ),
    }

    cache_file = tmp_path / "cache.pkl"
    cache = FeatureCache(str(cache_file), enabled=True)
    cache.put_entry("DSCF9001", entry)
    cache.put_prompt_features(["p1", "p2"], np.ones((2, 768), dtype=np.float32))
    cache.save()

    reloaded = FeatureCache(str(cache_file), enabled=True)
    reloaded.load()
    loaded_entry = reloaded.get_valid_entry(
        "DSCF9001", fp1, cfg.crete_kernel_size, cfg.crete_grid_size
    )
    assert loaded_entry is not None
    assert reloaded.get_prompt_features(["p1", "p2"]) is not None

    # Modifying file invalidates stale fingerprint automatically
    dummy_jpg.write_bytes(b"synthetic_jpeg_bytes_v2_modified")
    fp2 = compute_pair_fingerprint(pair_info)
    assert reloaded.get_valid_entry("DSCF9001", fp2) is None

    # Compare direct cv_img evaluation vs zero-image cached evaluation
    base_fields = {
        "stem": "DSCF9001",
        "mode": SCENE_LANDSCAPE,
        "is_low_light": False,
        "is_long_exposure": False,
        "aes_score": 5.1,
        "brightness": float(np.mean(gray)),
        "eq_focal_mm": 35.0,
        "scene_probs": [0.05, 0.05, 0.80, 0.10],
        "has_animal_box": False,
        "animal_box": None,
    }
    direct_item = {**base_fields, "cv_img": bgr}
    cached_item = {**base_fields, "cv_img": None, "cache_entry": loaded_entry}

    evaluate_shot_quality(direct_item, cfg=cfg)
    evaluate_shot_quality(cached_item, cfg=cfg)

    assert cached_item["blur_score"] == direct_item["blur_score"]
    assert cached_item["overexposed_ratio"] == direct_item["overexposed_ratio"]
    assert cached_item["highlight_penalty"] == direct_item["highlight_penalty"]
    assert cached_item["score"] == direct_item["score"]
    assert cached_item["reject"] == direct_item["reject"]

