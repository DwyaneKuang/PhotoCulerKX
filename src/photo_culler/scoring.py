"""Scene-aware quality evaluation, CLIP uncertainty penalty, weighted 0-10 scoring, and star rating."""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from .config import (
    SCENE_ARCHITECTURE,
    SCENE_LANDSCAPE,
    SCENE_PORTRAIT,
    SCENE_WILDLIFE,
    CullerConfig,
)
from .metrics import (
    compute_crete_blur_score,
    exposure_metrics_from_histogram,
    mean_top_ratio_from_sorted_grid,
    top_percent_crete_blur,
)

FaceAnalyzerFn = Callable[[np.ndarray], tuple[Any, str, float | None]]
CachedPortraitResolverFn = Callable[[dict[str, Any]], dict[str, Any]]


def compute_clip_uncertainty_penalty(
    scene_probs: list[float],
    mode: str,
    is_telephoto_rescued: bool = False,
    has_animal_box: bool = False,
    cfg: CullerConfig | None = None,
) -> tuple[float, float]:
    """Compute top CLIP probability and uncertainty penalty (exempting YOLO-confirmed wildlife)."""
    cfg = cfg or CullerConfig()
    sorted_probs = sorted((float(p) for p in scene_probs), reverse=True)
    p1 = sorted_probs[0]
    p2 = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
    clip_margin = p1 - p2

    if is_telephoto_rescued or (mode == SCENE_WILDLIFE and has_animal_box):
        return round(p1, 3), 0.0

    if p1 < cfg.clip_confident_prob or clip_margin < cfg.clip_confident_margin:
        low_prob_pen = max(0.0, cfg.clip_confident_prob - p1) * cfg.clip_low_prob_weight
        low_margin_pen = (
            max(0.0, cfg.clip_confident_margin - clip_margin) * cfg.clip_low_margin_weight
        )
        clip_penalty = round(min(cfg.clip_penalty_cap, low_prob_pen + low_margin_pen), 2)
    else:
        clip_penalty = 0.0

    return round(p1, 3), clip_penalty


def compute_scene_final_score(
    mode: str,
    aes_score: float,
    blur_score: float,
    highlight_penalty: float,
    clip_penalty: float,
    reject_reason: str | None,
    eye_state: str = "n/a",
    has_animal_box: bool = False,
    is_low_light: bool = False,
    cfg: CullerConfig | None = None,
) -> float:
    """Compute genre-specific 0-10 final score with highlight and CLIP uncertainty deductions."""
    cfg = cfg or CullerConfig()
    if reject_reason is not None:
        return 0.0

    norm_aes = float(np.clip((aes_score - cfg.aes_norm_min) / cfg.aes_norm_span, 0.0, 1.0))

    if mode == SCENE_WILDLIFE:
        sharp_quality = float(
            np.clip((cfg.sharp_norm_max_blur - blur_score) / cfg.sharp_norm_span, 0.0, 1.0)
        )
        if not has_animal_box:
            sharp_quality *= cfg.wildlife_no_box_sharp_discount
        return max(0.0, (0.55 * norm_aes + 0.45 * sharp_quality) * 10.0 - clip_penalty)

    if mode == SCENE_PORTRAIT:
        if eye_state != "no_face":
            sharp_quality = float(
                np.clip(
                    (cfg.portrait_face_norm_max_blur - blur_score)
                    / cfg.portrait_face_norm_span,
                    0.0,
                    1.0,
                )
            )
            return max(0.0, (0.65 * norm_aes + 0.35 * sharp_quality) * 10.0 - clip_penalty)

        sharp_quality = (
            float(
                np.clip(
                    (cfg.sharp_norm_max_blur - blur_score) / cfg.sharp_norm_span,
                    0.0,
                    1.0,
                )
            )
            * cfg.portrait_no_face_sharp_discount
        )
        return max(0.0, (0.80 * norm_aes + 0.20 * sharp_quality) * 10.0 - clip_penalty)

    # Landscape / Architecture
    if is_low_light:
        sharp_quality = float(
            np.clip(
                (cfg.night_sharp_norm_max_blur - blur_score) / cfg.night_sharp_norm_span,
                0.0,
                1.0,
            )
        )
    else:
        sharp_quality = float(
            np.clip((cfg.sharp_norm_max_blur - blur_score) / cfg.sharp_norm_span, 0.0, 1.0)
        )
    return max(
        0.0,
        (0.80 * norm_aes + 0.20 * sharp_quality) * 10.0 - highlight_penalty - clip_penalty,
    )


def evaluate_shot_quality(
    item: dict[str, Any],
    face_analyzer: FaceAnalyzerFn | None = None,
    cached_portrait_resolver: CachedPortraitResolverFn | None = None,
    cfg: CullerConfig | None = None,
) -> None:
    """Stage 3 per-shot quality assessment using cached primitives or direct cv_img evaluation."""
    cfg = cfg or CullerConfig()
    entry = item.get("cache_entry")
    mode = item["mode"]
    is_low_light = item["is_low_light"]
    aes_score = item["aes_score"]
    reject_reason: str | None = None
    eye_state = "n/a"
    p_blink: float | None = None
    used_animal_roi = False
    highlight_penalty = 0.0

    ksize = cfg.crete_kernel_size
    grid_sz = cfg.crete_grid_size

    if entry is not None:
        _, overexposed_ratio = exposure_metrics_from_histogram(
            entry["gray_hist"],
            overexposed_pixel_value=cfg.overexposed_pixel_value,
        )
        global_blur = (
            float(entry["global_blur_lowlight"])
            if is_low_light
            else float(entry["global_blur_raw"])
        )
        sorted_grid = (
            entry["grid_blur_lowlight"] if is_low_light else entry["grid_blur_raw"]
        )
        gray = None
        eval_gray = None
        img_h = img_w = 0
    else:
        cv_img = item["cv_img"]
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        eval_gray = cv2.GaussianBlur(gray, (3, 3), 0) if is_low_light else gray
        img_h, img_w = eval_gray.shape[:2]
        overexposed_ratio = float(np.mean(gray > cfg.overexposed_pixel_value))
        global_blur = None
        sorted_grid = None

    if mode == SCENE_PORTRAIT:
        if entry is not None and cached_portrait_resolver is not None:
            p_info = cached_portrait_resolver(item)
            if p_info["has_face"]:
                eye_state = p_info["eye_state"]
                p_blink = p_info["p_blink"]
                blur_score = float(p_info["blur_score"])
                if eye_state == "blink":
                    reject_reason = "blink"
                elif blur_score > cfg.portrait_face_blur_limit:
                    reject_reason = "portrait_eye_out_of_focus"
            else:
                eye_state = "no_face"
                assert sorted_grid is not None
                blur_score = mean_top_ratio_from_sorted_grid(sorted_grid, top_ratio=0.20)
                if blur_score > cfg.portrait_no_face_blur_limit:
                    reject_reason = "portrait_out_of_focus"
        else:
            assert eval_gray is not None
            best_face = None
            if face_analyzer is not None and item.get("cv_img") is not None:
                best_face, eye_state, p_blink = face_analyzer(item["cv_img"])
            else:
                eye_state = "no_face"

            if best_face is not None:
                fx, fy, fw, fh = (
                    float(best_face[0]),
                    float(best_face[1]),
                    float(best_face[2]),
                    float(best_face[3]),
                )
                cx, cy = fx + fw * 0.5, fy + fh * 0.5
                box_w, box_h = max(fw, 40.0), max(fh, 40.0)
                fx1 = max(0, int(round(cx - box_w * 0.5)))
                fy1 = max(0, int(round(cy - box_h * 0.5)))
                fx2 = min(img_w, fx1 + int(round(box_w)))
                fy2 = min(img_h, fy1 + int(round(box_h)))
                if fx2 - fx1 < 40 and img_w >= 40:
                    fx1 = max(0, fx2 - 40)
                if fy2 - fy1 < 40 and img_h >= 40:
                    fy1 = max(0, fy2 - 40)
                face_roi = eval_gray[fy1:fy2, fx1:fx2]

                if face_roi.size > 0 and min(face_roi.shape[:2]) >= ksize:
                    blur_score = compute_crete_blur_score(face_roi, kernel_size=ksize)
                    if eye_state == "blink":
                        reject_reason = "blink"
                    elif blur_score > cfg.portrait_face_blur_limit:
                        reject_reason = "portrait_eye_out_of_focus"
                else:
                    eye_state = "no_face"
                    blur_score = top_percent_crete_blur(
                        eval_gray, top_ratio=0.20, grid=grid_sz, kernel_size=ksize
                    )
                    if blur_score > cfg.portrait_no_face_blur_limit:
                        reject_reason = "portrait_out_of_focus"
            else:
                eye_state = "no_face"
                blur_score = top_percent_crete_blur(
                    eval_gray, top_ratio=0.20, grid=grid_sz, kernel_size=ksize
                )
                if blur_score > cfg.portrait_no_face_blur_limit:
                    reject_reason = "portrait_out_of_focus"

    elif mode == SCENE_WILDLIFE:
        used_animal_roi = False
        det = item.get("animal_det")
        if entry is not None:
            assert sorted_grid is not None
            if det is not None and det.get("roi_valid"):
                blur_val = (
                    det["roi_blur_lowlight"] if is_low_light else det["roi_blur_raw"]
                )
                blur_score = float(blur_val)
                used_animal_roi = True
            else:
                blur_score = mean_top_ratio_from_sorted_grid(sorted_grid, top_ratio=0.20)
        else:
            assert eval_gray is not None
            if item["animal_box"] is not None:
                x1, y1, x2, y2 = item["animal_box"]
                pad_x = (x2 - x1) * 0.10
                pad_y = (y2 - y1) * 0.10
                cx1 = max(0, int(round(x1 - pad_x)))
                cy1 = max(0, int(round(y1 - pad_y)))
                cx2 = min(img_w, int(round(x2 + pad_x)))
                cy2 = min(img_h, int(round(y2 + pad_y)))
                animal_roi = eval_gray[cy1:cy2, cx1:cx2]
                if animal_roi.size > 0 and min(animal_roi.shape[:2]) >= ksize:
                    blur_score = compute_crete_blur_score(animal_roi, kernel_size=ksize)
                    used_animal_roi = True
                else:
                    blur_score = top_percent_crete_blur(
                        eval_gray, top_ratio=0.20, grid=grid_sz, kernel_size=ksize
                    )
            else:
                blur_score = top_percent_crete_blur(
                    eval_gray, top_ratio=0.20, grid=grid_sz, kernel_size=ksize
                )

        eco_blur_limit = (
            cfg.wildlife_box_blur_limit if used_animal_roi else cfg.wildlife_grid_blur_limit
        )
        if blur_score > eco_blur_limit:
            reject_reason = "wildlife_out_of_focus"

    elif mode == SCENE_LANDSCAPE:
        if entry is not None:
            assert sorted_grid is not None and global_blur is not None
            if item["is_long_exposure"]:
                blur_score = mean_top_ratio_from_sorted_grid(sorted_grid, top_ratio=0.15)
            else:
                blur_score = 0.5 * global_blur + 0.5 * mean_top_ratio_from_sorted_grid(
                    sorted_grid, top_ratio=0.50
                )
        else:
            assert eval_gray is not None
            if item["is_long_exposure"]:
                blur_score = top_percent_crete_blur(
                    eval_gray, top_ratio=0.15, grid=grid_sz, kernel_size=ksize
                )
            else:
                blur_score = 0.5 * compute_crete_blur_score(
                    eval_gray, kernel_size=ksize
                ) + 0.5 * top_percent_crete_blur(
                    eval_gray, top_ratio=0.50, grid=grid_sz, kernel_size=ksize
                )

        if not is_low_light:
            if overexposed_ratio > cfg.landscape_reject_overexposed:
                reject_reason = "landscape_overexposed"
            elif overexposed_ratio > cfg.landscape_penalty_overexposed:
                highlight_penalty = (
                    overexposed_ratio - cfg.landscape_penalty_overexposed
                ) * cfg.landscape_penalty_slope

        landscape_blur_limit = (
            cfg.night_scene_blur_limit if is_low_light else cfg.day_scene_blur_limit
        )
        if reject_reason is None and blur_score > landscape_blur_limit:
            reject_reason = "landscape_blurry"

    else:  # SCENE_ARCHITECTURE
        if entry is not None:
            assert sorted_grid is not None and global_blur is not None
            if item["is_long_exposure"]:
                blur_score = mean_top_ratio_from_sorted_grid(sorted_grid, top_ratio=0.15)
            else:
                blur_score = 0.5 * global_blur + 0.5 * mean_top_ratio_from_sorted_grid(
                    sorted_grid, top_ratio=0.50
                )
        else:
            assert eval_gray is not None
            if item["is_long_exposure"]:
                blur_score = top_percent_crete_blur(
                    eval_gray, top_ratio=0.15, grid=grid_sz, kernel_size=ksize
                )
            else:
                blur_score = 0.5 * compute_crete_blur_score(
                    eval_gray, kernel_size=ksize
                ) + 0.5 * top_percent_crete_blur(
                    eval_gray, top_ratio=0.50, grid=grid_sz, kernel_size=ksize
                )

        if not is_low_light:
            if overexposed_ratio > cfg.architecture_reject_overexposed:
                reject_reason = "architecture_overexposed"
            elif overexposed_ratio > cfg.architecture_penalty_overexposed:
                highlight_penalty = min(
                    cfg.architecture_penalty_cap,
                    (overexposed_ratio - cfg.architecture_penalty_overexposed)
                    * cfg.architecture_penalty_slope,
                )

        arch_blur_limit = (
            cfg.night_scene_blur_limit if is_low_light else cfg.day_scene_blur_limit
        )
        if reject_reason is None and blur_score > arch_blur_limit:
            reject_reason = "architecture_blurry"

    clip_max_prob, clip_penalty = compute_clip_uncertainty_penalty(
        item["scene_probs"],
        mode,
        is_telephoto_rescued=item.get("is_telephoto_rescued", False),
        has_animal_box=item["has_animal_box"],
        cfg=cfg,
    )

    final_score = compute_scene_final_score(
        mode,
        aes_score,
        blur_score,
        highlight_penalty,
        clip_penalty,
        reject_reason,
        eye_state=eye_state,
        has_animal_box=used_animal_roi,
        is_low_light=is_low_light,
        cfg=cfg,
    )

    item["blur_score"] = round(blur_score, 3)
    item["overexposed_ratio"] = round(overexposed_ratio, 3)
    item["highlight_penalty"] = round(highlight_penalty, 3)
    item["clip_max_prob"] = clip_max_prob
    item["clip_penalty"] = clip_penalty
    item["aes_score"] = round(aes_score, 2)
    item["brightness"] = round(item["brightness"], 1)
    item["eq_focal_mm"] = (
        round(item["eq_focal_mm"], 1) if item["eq_focal_mm"] is not None else None
    )
    item["eye_state"] = eye_state
    item["p_blink"] = round(p_blink, 3) if p_blink is not None else None
    item["score"] = round(final_score, 2)
    item["reject"] = reject_reason
    item.pop("cv_img", None)
    item.pop("cache_entry", None)
    item.pop("pair_info", None)
    item.pop("animal_det", None)


def assign_cluster_ratings(
    clusters: list[list[dict[str, Any]]],
    cfg: CullerConfig | None = None,
) -> dict[str, Any]:
    """Assign 1-5 star ratings, XMP color labels, and macOS Finder tags across all burst clusters."""
    cfg = cfg or CullerConfig()
    cluster_bests: list[dict[str, Any] | None] = []
    for group in clusters:
        valid_in_group = [x for x in group if not x["reject"]]
        best_in_group = (
            max(valid_in_group, key=lambda x: x["score"]) if valid_in_group else None
        )
        cluster_bests.append(best_in_group)

    # 1. Wildlife dedicated 5-star threshold: median of wildlife cluster winners, floored at wildlife_min_star5_score
    wildlife_best_scores = [
        b["score"]
        for b in cluster_bests
        if b is not None and b["mode"] == SCENE_WILDLIFE
    ]
    wildlife_top_threshold = (
        round(
            max(
                cfg.wildlife_min_star5_score,
                float(np.percentile(wildlife_best_scores, cfg.wildlife_star5_percentile)),
            ),
            4,
        )
        if wildlife_best_scores
        else cfg.wildlife_min_star5_score
    )

    # 2. Non-wildlife cluster winners split into daytime (p75) and low-light (p60) pools
    day_best_scores = [
        b["score"]
        for b in cluster_bests
        if b is not None and b["mode"] != SCENE_WILDLIFE and not b["is_low_light"]
    ]
    night_best_scores = [
        b["score"]
        for b in cluster_bests
        if b is not None and b["mode"] != SCENE_WILDLIFE and b["is_low_light"]
    ]
    day_top_threshold = (
        round(float(np.percentile(day_best_scores, cfg.day_star5_percentile)), 4)
        if day_best_scores
        else cfg.default_star5_fallback_score
    )
    night_top_threshold = (
        round(float(np.percentile(night_best_scores, cfg.night_star5_percentile)), 4)
        if night_best_scores
        else cfg.default_star5_fallback_score
    )

    stats = {
        "5_star_pick_green": 0,
        "4_star_select_yellow": 0,
        "3_star_burst_alt": 0,
        "2_star_duplicate": 0,
        "1_star_reject_red": 0,
    }
    mode_stats = {
        SCENE_PORTRAIT: 0,
        SCENE_WILDLIFE: 0,
        SCENE_LANDSCAPE: 0,
        SCENE_ARCHITECTURE: 0,
    }

    for group, best_in_group in zip(clusters, cluster_bests):
        for item in group:
            mode_stats[item["mode"]] += 1

            if item["reject"] is not None:
                rating, xmp_label, finder_tag = 1, "Red", "Red\n6"
                stats["1_star_reject_red"] += 1

            elif item["mode"] == SCENE_WILDLIFE:
                if item is best_in_group and item["score"] >= wildlife_top_threshold:
                    rating, xmp_label, finder_tag = 5, "Green", "Green\n2"
                    stats["5_star_pick_green"] += 1
                elif item is best_in_group:
                    rating, xmp_label, finder_tag = 4, "Yellow", "Yellow\n5"
                    stats["4_star_select_yellow"] += 1
                else:
                    rating, xmp_label, finder_tag = 3, "", None
                    stats["3_star_burst_alt"] += 1

            else:
                target_threshold = (
                    night_top_threshold if item["is_low_light"] else day_top_threshold
                )
                if item is best_in_group and item["score"] >= target_threshold:
                    rating, xmp_label, finder_tag = 5, "Green", "Green\n2"
                    stats["5_star_pick_green"] += 1
                elif item is best_in_group:
                    rating, xmp_label, finder_tag = 4, "Yellow", "Yellow\n5"
                    stats["4_star_select_yellow"] += 1
                else:
                    rating, xmp_label, finder_tag = 2, "", None
                    stats["2_star_duplicate"] += 1

            item["rating"] = rating
            item["xmp_label"] = xmp_label
            item["finder_tag"] = finder_tag

    return {
        "stats": stats,
        "mode_stats": mode_stats,
        "wildlife_top_threshold": wildlife_top_threshold,
        "day_top_threshold": day_top_threshold,
        "night_top_threshold": night_top_threshold,
        "wildlife_pool_count": len(wildlife_best_scores),
        "day_pool_count": len(day_best_scores),
        "night_pool_count": len(night_best_scores),
    }
