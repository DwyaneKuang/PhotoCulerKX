"""Command-line interface and main orchestration pipeline for Smart Photo Culler."""

from __future__ import annotations

import argparse
import os
from typing import Sequence

from tqdm import tqdm

from .cache import FeatureCache, default_cache_file_for_folder
from .clustering import build_burst_clusters
from .config import CullerConfig
from .detectors import (
    ModelManager,
    assign_group_scenes_and_yolo,
    extract_all_shot_features,
)
from .exporters import export_classification_report, write_xmp_and_tags
from .io_exif import pair_raw_and_jpeg
from .scoring import assign_cluster_ratings, evaluate_shot_quality


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="photo-culler",
        description="Scene-aware AI photo culling pipeline with persistent feature caching, burst clustering, OpenCLIP, YOLO11n wildlife rescue, and Crete perceptual blur scoring.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to the input directory containing RAW and/or JPEG photos.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Path to YAML configuration file (defaults to configs/default.yaml if present).",
    )
    parser.add_argument(
        "--output-csv",
        "-o",
        default="classification_report.csv",
        help="Output path for the diagnostic CSV report (default: ./classification_report.csv).",
    )
    parser.add_argument(
        "--no-finder-tags",
        action="store_true",
        help="Disable writing macOS Finder extended-attribute color tags.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing .xmp sidecar files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full analysis and export CSV report without writing .xmp sidecars or Finder tags.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading and writing the persistent feature cache for this run.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Ignore existing cached features and rebuild the cache from scratch.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Custom directory for feature cache files (default: <project_root>/.cache).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="CLIP image encoding batch size when tokenizing uncached photos (default: 16).",
    )
    return parser


def run_pipeline(
    photo_folder: str,
    cfg: CullerConfig,
    output_csv: str | None = "classification_report.csv",
    dry_run: bool = False,
    rebuild_cache: bool = False,
) -> int:
    """Execute the full 3-stage photo culling pipeline with incremental feature caching."""
    folder = os.path.abspath(os.path.expanduser(photo_folder))
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Input photo directory not found: {folder}")

    pairs = pair_raw_and_jpeg(folder)
    print(f"Identified {len(pairs)} shutter captures (RAW + JPEG automatically paired)...")
    if not pairs:
        print("No supported RAW or JPEG files found. Exiting.")
        return 0

    cache_file = (
        default_cache_file_for_folder(folder, cfg.resolved_cache_dir())
        if cfg.enable_cache
        else None
    )
    cache = FeatureCache(cache_file, enabled=cfg.enable_cache)
    if cfg.enable_cache:
        if rebuild_cache:
            cache.clear()
            print(f"Rebuilding feature cache: {cache_file}")
        else:
            cache.load()

    model_mgr = ModelManager(cfg=cfg)

    # Stage 1: Load cached features or batch-tokenize uncached photos + burst clustering
    raw_items, failed, cache_stats = extract_all_shot_features(
        pairs,
        model_mgr=model_mgr,
        cfg=cfg,
        cache=cache if cfg.enable_cache else None,
        show_progress=True,
    )
    if cfg.enable_cache:
        print(
            f"Feature cache summary: {cache_stats['hits']} cached, "
            f"{cache_stats['misses']} newly tokenized ({cache_file})"
        )

    clusters = build_burst_clusters(raw_items, cfg=cfg)
    print(f"Completed time + adaptive pHash burst clustering: {len(clusters)} burst groups.")

    # Stage 2: Group-level scene majority voting & targeted high-resolution YOLO11n wildlife detection
    assign_group_scenes_and_yolo(
        clusters,
        model_mgr=model_mgr,
        cfg=cfg,
        cache=cache if cfg.enable_cache else None,
    )

    # Stage 3: Genre-specific quality evaluation, weighted 0-10 scoring, and star-rating calibration
    _, eye_text_np = model_mgr.get_text_features_np(
        cache=cache if cfg.enable_cache else None
    )
    portrait_resolver = lambda it: model_mgr.resolve_cached_portrait(
        it,
        eye_text_features_np=eye_text_np,
        cfg=cfg,
        cache=cache if cfg.enable_cache else None,
    )

    results = [item for group in clusters for item in group]
    for item in tqdm(results, desc="3/3 Quality & Score", dynamic_ncols=True):
        evaluate_shot_quality(
            item,
            face_analyzer=model_mgr.analyze_portrait_face,
            cached_portrait_resolver=portrait_resolver,
            cfg=cfg,
        )

    if cfg.enable_cache:
        cache.save()

    rating_summary = assign_cluster_ratings(clusters, cfg=cfg)
    stats = rating_summary["stats"]
    mode_stats = rating_summary["mode_stats"]
    wildlife_top_threshold = rating_summary["wildlife_top_threshold"]
    day_top_threshold = rating_summary["day_top_threshold"]
    night_top_threshold = rating_summary["night_top_threshold"]
    low_light_count = sum(1 for r in results if r["is_low_light"])
    long_exp_count = sum(1 for r in results if r["is_long_exposure"])

    if dry_run:
        print("[DRY RUN] Skipped writing .xmp sidecars and macOS Finder color tags.")
    else:
        for item in results:
            write_xmp_and_tags(
                folder,
                item["stem"],
                item["files"],
                item["rating"],
                item["xmp_label"],
                item["finder_tag"],
                write_finder_tags=cfg.write_finder_tags,
                overwrite_xmp=cfg.overwrite_xmp,
            )

    if output_csv:
        report_csv_path = os.path.abspath(os.path.expanduser(output_csv))
        export_classification_report(report_csv_path, results)
    else:
        report_csv_path = None

    print(f"\nCulling complete! {len(clusters)} burst groups processed: {stats}")
    print(
        f"Scene distribution: {mode_stats} | "
        f"Environment flags: low_light={low_light_count}, long_exposure={long_exp_count}"
    )
    print(
        f"5-star thresholds: "
        f"day={day_top_threshold:.2f} (p{cfg.day_star5_percentile:.0f}, {rating_summary['day_pool_count']} groups) | "
        f"low_light={night_top_threshold:.2f} (p{cfg.night_star5_percentile:.0f}, {rating_summary['night_pool_count']} groups) | "
        f"wildlife={wildlife_top_threshold:.2f} (p{cfg.wildlife_star5_percentile:.0f} & >={cfg.wildlife_min_star5_score:.1f}, "
        f"{rating_summary['wildlife_pool_count']} groups)"
    )
    if report_csv_path:
        print(f"Exported diagnostic CSV report: {report_csv_path}")

    if results:
        print("\n--- Classification & Scoring Preview (First 15 Shots) ---")
        print(
            f"{'Stem':<16} | {'Grp':>4} | {'Scene':<12} | {'Star':>4} | "
            f"{'Score':>5} | {'LowL':<4} | {'Blur':>6} | Reason"
        )
        print("-" * 114)
        for r in results[:15]:
            ll_str = "yes" if r["is_low_light"] else "no"
            print(
                f"{r['stem']:<16} | {r['cluster_id']:>4} | {r['mode']:<12} | {r['rating']:>3}* | "
                f"{r['score']:>5.2f} | {ll_str:<4} | {r['blur_score']:>6.3f} | {r['mode_reason']}"
            )

    if failed:
        print(f"Skipped {len(failed)} unreadable capture(s).")
    if not dry_run:
        print(
            "Done! Filter by Green tags in macOS Finder or import into Lightroom / Capture One / Darktable."
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = CullerConfig.from_yaml(args.config)
    if args.no_finder_tags:
        cfg.write_finder_tags = False
    if args.no_overwrite:
        cfg.overwrite_xmp = False
    if args.no_cache:
        cfg.enable_cache = False
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.batch_size is not None and args.batch_size > 0:
        cfg.clip_batch_size = args.batch_size

    return run_pipeline(
        photo_folder=args.input,
        cfg=cfg,
        output_csv=args.output_csv,
        dry_run=args.dry_run,
        rebuild_cache=args.rebuild_cache,
    )
