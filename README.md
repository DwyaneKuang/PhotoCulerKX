# Smart Photo Culler

English | [简体中文](README_zh.md)

Scene-aware AI photo culling pipeline for hybrid **RAW + JPEG** shoots. Built on **OpenCLIP (`ViT-L-14`)**, **LAION Aesthetic V2**, **OpenCV YuNet**, **Ultralytics `YOLO11n`**, and the **Crete perceptual blur metric**, it groups bursts, runs genre-specific quality gates, and writes non-destructive **Adobe `.xmp` sidecars** plus **macOS Finder color tags**.

## Pipeline

```mermaid
flowchart LR
    A["RAW + JPEG"] --> B["EXIF + Feature Cache"]
    B --> C["Time + Adaptive pHash Clustering"]
    C --> D["Group CLIP Voting + Telephoto YOLO11n"]
    D --> E["Genre Blur / Eye / Exposure Scoring"]
    E --> F[".xmp + Finder Tags + CSV"]
```

## Highlights

- **Burst-First Consistency**: Pairs RAW + companion JPEG per shutter, normalizes APS-C focal lengths (`1.5x` default), and groups bursts via a `<=10s` window + high-shutter telephoto adaptive `pHash`.
- **Super-Telephoto Wildlife Rescue**: Splits `landscape` vs `architecture` via group voting and runs `1024px` `YOLO11n` only on `wildlife` or `>=400mm` eq. groups to rescue small wild animals (`0.05%–4%` area, excluding cats/dogs and skipping people).
- **Sunglasses-Safe Portrait Check**: Runs a 3-way CLIP check (`open` / `blink` / `sunglasses`) on 15%-padded faces while measuring Crete blur strictly inside the tight face box to ignore background bokeh.
- **Orthogonal Low-Light & Long-Exposure Adaptation**: Treats `is_low_light` (`ISO >= 3200` or dark unclipped frames) and `is_long_exposure` (`>= 0.5s`) as orthogonal flags—protecting night highlights and relaxing cave/night blur thresholds.
- **Persistent Feature Cache & Calibrated 1–5★ Rating**: Caches 768-dim CLIP embeddings, histograms, and Crete grids under `.cache/` so parameter re-runs finish 1,000+ photos in `<1s`, calibrating 5★ cutoffs independently across **Day (`p75`)**, **Low-Light (`p60`)**, and **Wildlife (`p50 >= 4.5`)**.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> Missing model weights (`sac+logos+ava1-l14-linearMSE.pth`, `face_detection_yunet_2023mar.onnx`, `yolo11n.pt`) download automatically on first run. Apple Silicon uses `MPS` acceleration automatically.

## CLI Usage

```bash
# Full run: writes .xmp sidecars, macOS Finder color tags, and ./classification_report.csv
python -m photo_culler --input "/path/to/photos"

# Dry run with custom YAML preset (analyzes & exports CSV without modifying photo folder)
python -m photo_culler -i "/path/to/photos" -c configs/default.yaml -o report.csv --dry-run

# Other common flags
python -m photo_culler -i "/path/to/photos" --no-overwrite --no-finder-tags
python -m photo_culler -i "/path/to/photos" --rebuild-cache --batch-size 16
```

| Rating | Label / Finder Tag | Rule |
| :---: | :---: | :--- |
| **5 ★** | `Green` | Cluster winner meeting pool threshold (`day p75`, `low_light p60`, or `wildlife p50 >= 4.5`) |
| **4 ★** | `Yellow` | Cluster winner below 5-star threshold |
| **3 ★ / 2 ★** | *(none)* | Non-rejected `wildlife` action alternates (`3★`) or other burst duplicates (`2★`) |
| **1 ★** | `Red` | Technical reject (blink, subject/edge blur, or severe highlight clipping) |

## Project Layout & Tests

```text
├── configs/default.yaml       # Thresholds, weights, and crop factor
├── src/photo_culler/          # Modular package (cli, config, cache, io_exif, clustering, detectors, metrics, scoring, exporters)
└── tests/test_core.py         # Fast model-free unit tests
```

```bash
pytest -q
```
