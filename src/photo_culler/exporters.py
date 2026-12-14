"""XMP sidecar writer, cross-platform macOS Finder color tagger, and CSV report exporter."""

from __future__ import annotations

import csv
import ctypes
import os
import plistlib
import sys
from typing import Any

_macos_libc = None
if sys.platform == "darwin":
    try:
        _macos_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        _macos_libc.setxattr.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        _macos_libc.setxattr.restype = ctypes.c_int
        _macos_libc.removexattr.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        _macos_libc.removexattr.restype = ctypes.c_int
    except OSError:
        _macos_libc = None


def set_macos_finder_tag(
    filepath: str,
    finder_tag: str | None,
    enabled: bool = True,
) -> None:
    """Write or clear macOS Finder extended-attribute color tags; safely no-ops on non-macOS platforms."""
    if not enabled or sys.platform != "darwin" or _macos_libc is None:
        return

    path_bytes = os.fsencode(filepath)
    attr_bytes = b"com.apple.metadata:_kMDItemUserTags"
    if finder_tag:
        plist_data = plistlib.dumps([finder_tag], fmt=plistlib.FMT_BINARY)
        rc = _macos_libc.setxattr(
            path_bytes, attr_bytes, plist_data, len(plist_data), 0, 0
        )
        if rc != 0:
            err = ctypes.get_errno()
            print(
                f"[WARN] Failed to set Finder tag ({os.path.basename(filepath)}): {os.strerror(err)}"
            )
    else:
        rc = _macos_libc.removexattr(path_bytes, attr_bytes, 0)
        if rc != 0:
            err = ctypes.get_errno()
            # ENOATTR (93 on macOS) indicates no prior tag was present
            if err != 93:
                print(
                    f"[WARN] Failed to clear Finder tag ({os.path.basename(filepath)}): {os.strerror(err)}"
                )


def write_xmp_and_tags(
    folder: str,
    stem: str,
    all_files: list[str],
    rating: int,
    xmp_label: str,
    finder_tag: str | None,
    write_finder_tags: bool = True,
    overwrite_xmp: bool = True,
) -> None:
    """Write Adobe-compatible `.xmp` sidecar and synchronize macOS Finder color tags."""
    xmp_path = os.path.join(folder, f"{stem}.xmp")
    if overwrite_xmp or not os.path.exists(xmp_path):
        label_line = f"\n   <xmp:Label>{xmp_label}</xmp:Label>" if xmp_label else ""
        xmp_content = f'''<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/">
   <xmp:Rating>{rating}</xmp:Rating>{label_line}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>'''
        with open(xmp_path, "w", encoding="utf-8") as f:
            f.write(xmp_content)

    for fpath in all_files:
        set_macos_finder_tag(fpath, finder_tag, enabled=write_finder_tags)


def export_classification_report(report_path: str, rows: list[dict[str, Any]]) -> None:
    """Export per-shot burst group, scene classification, metrics, penalties, and star ratings to CSV."""
    headers = [
        "stem",
        "cluster_id",
        "scene",
        "low_light",
        "long_exposure",
        "scene_reason",
        "yolo_animal_box",
        "eye_state",
        "rating",
        "reject_reason",
        "final_score",
        "aesthetic_score",
        "crete_blur",
        "overexposed_ratio",
        "highlight_penalty",
        "mean_brightness",
        "exif_iso",
        "eq_focal_mm",
        "shutter_sec",
        "clip_max_prob",
        "clip_penalty",
        "clip_portrait",
        "clip_wildlife",
        "clip_landscape",
        "clip_architecture",
        "clip_blink",
    ]
    parent_dir = os.path.dirname(os.path.abspath(report_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            exp_str = (
                f"{r['exposure_time']:.6g}" if r["exposure_time"] is not None else ""
            )
            blink_str = r["p_blink"] if r["p_blink"] is not None else ""
            writer.writerow(
                [
                    r["stem"],
                    r["cluster_id"],
                    r["mode"],
                    "yes" if r["is_low_light"] else "no",
                    "yes" if r["is_long_exposure"] else "no",
                    r["mode_reason"],
                    "yes" if r["has_animal_box"] else "no",
                    r.get("eye_state", "n/a"),
                    r.get("rating", ""),
                    r["reject"] or "",
                    f"{r['score']:.2f}",
                    r["aes_score"],
                    r["blur_score"],
                    f"{r['overexposed_ratio']:.3f}",
                    r["highlight_penalty"],
                    r["brightness"],
                    r["iso"] if r["iso"] is not None else "",
                    r["eq_focal_mm"] if r["eq_focal_mm"] is not None else "",
                    exp_str,
                    r["clip_max_prob"],
                    r["clip_penalty"],
                    r["p_portrait"],
                    r["p_wildlife"],
                    r["p_landscape"],
                    r["p_arch"],
                    blink_str,
                ]
            )
