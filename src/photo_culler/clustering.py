"""Time-windowed and adaptive pHash burst clustering."""

from __future__ import annotations

from typing import Any

from .config import CullerConfig


def build_burst_clusters(
    items: list[dict[str, Any]],
    cfg: CullerConfig | None = None,
) -> list[list[dict[str, Any]]]:
    """Sort shots chronologically (falling back to filename stem) and group consecutive burst frames."""
    cfg = cfg or CullerConfig()

    sorted_items = sorted(
        items,
        key=lambda x: (
            (0, x["timestamp"], x["stem"])
            if x.get("timestamp") is not None
            else (1, 0.0, x["stem"])
        ),
    )

    clusters: list[list[dict[str, Any]]] = []
    for item in sorted_items:
        if not clusters:
            clusters.append([item])
            continue

        prev_item = clusters[-1][-1]
        eq_focal = item.get("eq_focal_mm")
        exp_time = item.get("exposure_time")
        if (
            eq_focal is not None
            and eq_focal >= cfg.telephoto_burst_eq_focal_mm
            and exp_time is not None
            and exp_time <= cfg.telephoto_burst_max_shutter_sec
        ):
            effective_threshold = max(
                cfg.min_burst_hash_threshold,
                cfg.burst_hash_threshold - cfg.telephoto_burst_hash_delta,
            )
        else:
            effective_threshold = cfg.burst_hash_threshold

        hash_diff = item["phash"] - prev_item["phash"]
        curr_ts = item.get("timestamp")
        prev_ts = prev_item.get("timestamp")
        time_ok = (
            curr_ts is None
            or prev_ts is None
            or abs(curr_ts - prev_ts) <= cfg.burst_time_window_sec
        )

        if hash_diff <= effective_threshold and time_ok:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    for cid, group in enumerate(clusters, start=1):
        for item in group:
            item["cluster_id"] = cid

    return clusters
