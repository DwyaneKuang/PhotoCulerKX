"""Persistent on-disk feature cache for threshold-free instant re-culling."""

from __future__ import annotations

import hashlib
import os
import pickle
import re
import tempfile
from typing import Any

import numpy as np

CACHE_SCHEMA_VERSION = 1


def compute_pair_fingerprint(pair_info: dict[str, list[str]]) -> tuple[tuple[str, int, int], ...]:
    """Compute a deterministic file-stat fingerprint for a paired RAW + JPEG capture."""
    sig: list[tuple[str, int, int]] = []
    for fpath in sorted(pair_info.get("raw", []) + pair_info.get("jpg", [])):
        st = os.stat(fpath)
        sig.append((os.path.basename(fpath), int(st.st_size), int(st.st_mtime_ns)))
    return tuple(sig)


def default_cache_file_for_folder(photo_folder: str, cache_dir: str) -> str:
    """Build a collision-free cache filename inside cache_dir for a target photo folder."""
    real_folder = os.path.realpath(os.path.abspath(os.path.expanduser(photo_folder)))
    digest = hashlib.sha256(real_folder.encode("utf-8")).hexdigest()[:12]
    base = os.path.basename(real_folder.rstrip(os.sep)) or "root"
    safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:40]
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"features_{safe_base}_{digest}.pkl")


def softmax_1d(logits: np.ndarray) -> list[float]:
    """Numerically stable 1D softmax in pure NumPy."""
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exps = np.exp(shifted)
    probs = exps / float(np.sum(exps))
    return [float(p) for p in probs]


class FeatureCache:
    """Manages per-folder persisted embeddings, histograms, Crete grids, and lazy ROI detections."""

    def __init__(self, cache_path: str | None, enabled: bool = True) -> None:
        self.cache_path = cache_path
        self.enabled = bool(enabled and cache_path)
        self.dirty = False
        self.text_prompt_cache: dict[tuple[str, ...], np.ndarray] = {}
        self.entries: dict[str, dict[str, Any]] = {}

    def load(self) -> None:
        """Load persisted cache payload from disk if present and schema-compatible."""
        if not self.enabled or not self.cache_path or not os.path.isfile(self.cache_path):
            return
        try:
            with open(self.cache_path, "rb") as f:
                payload = pickle.load(f)
            if (
                isinstance(payload, dict)
                and payload.get("schema_version") == CACHE_SCHEMA_VERSION
            ):
                self.entries = payload.get("entries", {}) or {}
                self.text_prompt_cache = payload.get("text_prompt_cache", {}) or {}
        except Exception as exc:
            print(f"[WARN] Ignoring unreadable feature cache ({self.cache_path}): {exc}")
            self.entries = {}
            self.text_prompt_cache = {}

    def clear(self) -> None:
        """Discard all in-memory cached entries (used by --rebuild-cache)."""
        self.entries = {}
        self.text_prompt_cache = {}
        self.dirty = True

    def get_valid_entry(
        self,
        stem: str,
        fingerprint: tuple[tuple[str, int, int], ...],
        crete_kernel_size: int = 9,
        crete_grid_size: int = 8,
    ) -> dict[str, Any] | None:
        """Return cached entry if its file fingerprint and Crete grid geometry match."""
        if not self.enabled:
            return None
        entry = self.entries.get(stem)
        if entry is None:
            return None
        if entry.get("fingerprint") != fingerprint:
            return None
        if (
            entry.get("crete_kernel_size") != crete_kernel_size
            or entry.get("crete_grid_size") != crete_grid_size
        ):
            return None
        return entry

    def put_entry(self, stem: str, entry: dict[str, Any]) -> None:
        """Insert or replace a shot's cached feature dictionary."""
        if not self.enabled:
            return
        self.entries[stem] = entry
        self.dirty = True

    def get_prompt_features(self, prompts: list[str] | tuple[str, ...]) -> np.ndarray | None:
        """Retrieve cached L2-normalized CLIP text embeddings for an exact prompt tuple."""
        if not self.enabled:
            return None
        return self.text_prompt_cache.get(tuple(prompts))

    def put_prompt_features(
        self, prompts: list[str] | tuple[str, ...], features: np.ndarray
    ) -> None:
        """Store L2-normalized CLIP text embeddings for an exact prompt tuple."""
        if not self.enabled:
            return
        key = tuple(prompts)
        arr = np.asarray(features, dtype=np.float32)
        existing = self.text_prompt_cache.get(key)
        if existing is None or not np.array_equal(existing, arr):
            self.text_prompt_cache[key] = arr
            self.dirty = True

    def mark_dirty(self) -> None:
        """Flag cache as modified (e.g. after lazy YOLO or portrait face updates)."""
        if self.enabled:
            self.dirty = True

    def save(self) -> None:
        """Atomically persist cache payload to disk when modified."""
        if not self.enabled or not self.dirty or not self.cache_path:
            return
        parent = os.path.dirname(os.path.abspath(self.cache_path))
        os.makedirs(parent, exist_ok=True)
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "text_prompt_cache": self.text_prompt_cache,
            "entries": self.entries,
        }
        fd, tmp_path = tempfile.mkstemp(prefix=".culler_cache_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, self.cache_path)
            self.dirty = False
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
