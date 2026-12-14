"""RAW + JPEG shutter pairing, preview image loading, and EXIF extraction."""

from __future__ import annotations

import io
import os
from collections import defaultdict
from datetime import datetime
from typing import Any

from PIL import Image, ImageOps

from .config import CullerConfig, JPG_EXTS, RAW_EXTS


def pair_raw_and_jpeg(folder: str) -> dict[str, dict[str, list[str]]]:
    """Group companion RAW and JPEG files sharing the same filename stem as a single shutter capture."""
    pairs: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"raw": [], "jpg": []})
    for fname in sorted(os.listdir(folder)):
        if fname.startswith("."):
            continue
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        stem, ext = os.path.splitext(fname)
        ext_lower = ext.lower()
        if ext_lower in RAW_EXTS:
            pairs[stem]["raw"].append(fpath)
        elif ext_lower in JPG_EXTS:
            pairs[stem]["jpg"].append(fpath)
    return pairs


def parse_positive_float(val: Any) -> float | None:
    """Parse EXIF rationals, (numerator, denominator) tuples, fraction strings, or numbers into positive floats."""
    if val is None:
        return None
    if isinstance(val, (tuple, list)) and val:
        if len(val) == 2 and all(isinstance(v, (int, float)) for v in val) and val[1] != 0:
            res = float(val[0]) / float(val[1])
            return res if res > 0 else None
        return parse_positive_float(val[0])
    if isinstance(val, str):
        s = val.strip().rstrip("\x00").strip()
        if "/" in s:
            parts = s.split("/", 1)
            try:
                num, den = float(parts[0]), float(parts[1])
                if den != 0:
                    res = num / den
                    return res if res > 0 else None
            except ValueError:
                return None
        try:
            v = float(s)
            return v if v > 0 else None
        except ValueError:
            return None
    try:
        v = float(val)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def parse_iso(val: Any) -> int | None:
    """Parse EXIF ISO value from scalar or sequence tags."""
    if val is None:
        return None
    if isinstance(val, (tuple, list)) and val:
        return parse_iso(val[0])
    try:
        v = int(float(val))
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def parse_exif_timestamp(val: Any) -> float | None:
    """Parse EXIF DateTimeOriginal / DateTime string into a Unix timestamp (seconds)."""
    if val is None:
        return None
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    if not isinstance(val, str):
        return None
    s = val.strip().rstrip("\x00").strip()
    if not s:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def extract_exif_from_pil(img: Image.Image, crop_factor: float = 1.5) -> dict[str, Any]:
    """Extract raw & 35mm-equivalent focal lengths, ISO, Unix timestamp, and shutter exposure time."""
    meta: dict[str, Any] = {
        "focal_35mm_exif": None,
        "phys_focal_mm": None,
        "eq_focal_mm": None,
        "iso": None,
        "timestamp": None,
        "exposure_time": None,
    }
    try:
        exif = img.getexif()
        if not exif:
            return meta
        exif_ifd = exif.get_ifd(0x8769) or {}

        # 1. Focal lengths: store both raw EXIF tags so eq_focal_mm can be recomputed if crop_factor changes
        focal_35 = parse_positive_float(exif_ifd.get(41989) or exif.get(41989))
        phys_focal = parse_positive_float(exif_ifd.get(37386) or exif.get(37386))
        meta["focal_35mm_exif"] = focal_35
        meta["phys_focal_mm"] = phys_focal
        meta["eq_focal_mm"] = resolve_eq_focal_mm(focal_35, phys_focal, crop_factor)

        # 2. ISO sensitivity: ISOSpeedRatings (34855), RecommendedExposureIndex (34866), or ISOSpeed (34867)
        iso_raw = (
            exif_ifd.get(34855)
            or exif_ifd.get(34866)
            or exif_ifd.get(34867)
            or exif.get(34855)
            or exif.get(34866)
            or exif.get(34867)
        )
        meta["iso"] = parse_iso(iso_raw)

        # 3. Capture timestamp: prefer DateTimeOriginal (36867), fall back to DateTime (306)
        dt_raw = (
            exif_ifd.get(36867)
            or exif.get(36867)
            or exif_ifd.get(306)
            or exif.get(306)
        )
        meta["timestamp"] = parse_exif_timestamp(dt_raw)

        # 4. Shutter exposure time in seconds: ExposureTime (33434)
        exp_raw = exif_ifd.get(33434) or exif.get(33434)
        meta["exposure_time"] = parse_positive_float(exp_raw)
    except Exception:
        pass
    return meta


def resolve_eq_focal_mm(
    focal_35mm_exif: float | None,
    phys_focal_mm: float | None,
    crop_factor: float = 1.5,
) -> float | None:
    """Compute 35mm-equivalent focal length from raw EXIF tags and sensor crop factor."""
    if focal_35mm_exif is not None and focal_35mm_exif > 0:
        return float(focal_35mm_exif)
    if phys_focal_mm is not None and phys_focal_mm > 0:
        return float(phys_focal_mm) * float(crop_factor)
    return None


def merge_exif(primary: dict[str, Any], fallback: dict[str, Any], crop_factor: float = 1.5) -> dict[str, Any]:
    """Fill missing EXIF keys in primary from fallback."""
    merged = {
        k: (primary[k] if primary.get(k) is not None else fallback.get(k))
        for k in ("focal_35mm_exif", "phys_focal_mm", "iso", "timestamp", "exposure_time")
    }
    merged["eq_focal_mm"] = resolve_eq_focal_mm(
        merged["focal_35mm_exif"], merged["phys_focal_mm"], crop_factor=crop_factor
    )
    return merged


def load_preview_and_exif(
    pair_info: dict[str, list[str]],
    cfg: CullerConfig | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Load RGB preview (preferring companion JPEG, falling back to RAW embedded preview/demosaic) and EXIF metadata."""
    crop_factor = cfg.aps_c_crop_factor if cfg is not None else 1.5

    if pair_info["jpg"]:
        with Image.open(pair_info["jpg"][0]) as img:
            exif_info = extract_exif_from_pil(img, crop_factor=crop_factor)
            preview = ImageOps.exif_transpose(img).convert("RGB")
        return preview, exif_info

    import rawpy

    raw_path = pair_info["raw"][0]
    exif_info: dict[str, Any] = {
        "focal_35mm_exif": None,
        "phys_focal_mm": None,
        "eq_focal_mm": None,
        "iso": None,
        "timestamp": None,
        "exposure_time": None,
    }
    try:
        with Image.open(raw_path) as raw_pil:
            exif_info = extract_exif_from_pil(raw_pil, crop_factor=crop_factor)
    except Exception:
        pass

    with rawpy.imread(raw_path) as raw:
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as img:
                    if any(
                        exif_info.get(k) is None
                        for k in ("focal_35mm_exif", "phys_focal_mm", "iso", "timestamp", "exposure_time")
                    ):
                        thumb_exif = extract_exif_from_pil(img, crop_factor=crop_factor)
                        exif_info = merge_exif(exif_info, thumb_exif, crop_factor=crop_factor)
                    thumb_img = ImageOps.exif_transpose(img).convert("RGB")
                if max(thumb_img.size) >= 800:
                    return thumb_img, exif_info
        except Exception:
            pass
        rgb = raw.postprocess(use_camera_wb=True, half_size=True)
        return Image.fromarray(rgb), exif_info
