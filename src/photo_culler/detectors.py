"""Lazy-loaded AI models (OpenCLIP, LAION Aesthetic V2, YuNet, YOLO11n), batched feature extraction, and caching."""

from __future__ import annotations

import os
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from .cache import FeatureCache, compute_pair_fingerprint, softmax_1d
from .config import (
    ALL_ANIMAL_CLASSES,
    SCENE_ARCHITECTURE,
    SCENE_LANDSCAPE,
    SCENE_PORTRAIT,
    SCENE_WILDLIFE,
    WILDLIFE_RESCUE_CLASSES,
    CullerConfig,
)
from .io_exif import load_preview_and_exif, resolve_eq_focal_mm
from .metrics import (
    compute_crete_blur_score,
    compute_exposure_metrics,
    compute_gray_histogram,
    compute_sorted_crete_grid,
    evaluate_environment_flags,
    exposure_metrics_from_histogram,
)

AES_WEIGHTS_FILENAME = "sac+logos+ava1-l14-linearMSE.pth"
AES_WEIGHTS_URL = (
    "https://github.com/christophschuhmann/improved-aesthetic-predictor/"
    "raw/main/sac+logos+ava1-l14-linearMSE.pth"
)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

YOLO_FILENAME = "yolo11n.pt"

SCENE_PROMPTS = [
    "a portrait photograph of a person or people",
    "a wildlife photograph of a bird, animal, or insect in nature",
    "a natural landscape photograph of mountains, forests, rivers, lakes, oceans, or scenery",
    "an architectural photograph of buildings, bridges, streets, interiors, or man-made structures",
]

EYE_PROMPTS = [
    "a close-up face of a person with eyes open looking clearly",
    "a close-up face of a person with eyes closed or blinking",
    "a close-up face of a person wearing sunglasses or dark glasses",
]


def detect_single_shot_scene(scene_probs: list[float]) -> tuple[str, str]:
    """Classify a single shot into one of the four primary genres based on CLIP probabilities."""
    p_portrait, p_wildlife, p_landscape, p_arch = scene_probs
    clip_scores = {
        SCENE_PORTRAIT: p_portrait,
        SCENE_WILDLIFE: p_wildlife,
        SCENE_LANDSCAPE: p_landscape,
        SCENE_ARCHITECTURE: p_arch,
    }
    top_scene = max(clip_scores, key=clip_scores.get)
    reason_map = {
        SCENE_PORTRAIT: f"CLIP portrait top ({p_portrait:.2f})",
        SCENE_WILDLIFE: f"CLIP wildlife top ({p_wildlife:.2f})",
        SCENE_LANDSCAPE: f"CLIP landscape top ({p_landscape:.2f})",
        SCENE_ARCHITECTURE: f"CLIP architecture top ({p_arch:.2f})",
    }
    return top_scene, reason_map[top_scene]


def load_scaled_cv_img(
    pair_info: dict[str, list[str]],
    cfg: CullerConfig | None = None,
) -> np.ndarray:
    """Decode preview image on demand and downscale its long edge to <= 1024px BGR."""
    pil_img, _ = load_preview_and_exif(pair_info, cfg=cfg)
    w, h = pil_img.size
    scale = min(1.0, 1024.0 / max(w, h))
    resized = (
        pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        if scale < 1.0
        else pil_img
    )
    return cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)


def classify_eye_probs(
    p_open: float,
    p_blink: float,
    p_sunglasses: float,
    cfg: CullerConfig,
) -> str:
    """Apply sunglasses priority and blink threshold to 3-way face eye probabilities."""
    if p_sunglasses > cfg.sunglasses_prob_threshold or (
        p_sunglasses >= p_open and p_sunglasses >= p_blink
    ):
        return "sunglasses"
    if p_blink > cfg.blink_prob_threshold:
        return "blink"
    return "open"


class ModelManager:
    """Granular lazy loader for OpenCLIP + Aesthetic V2, OpenCV YuNet, and Ultralytics YOLO11n."""

    def __init__(self, cfg: CullerConfig | None = None, device: str | None = None) -> None:
        self.cfg = cfg or CullerConfig()
        self._requested_device = device
        self.device: str = "cpu"
        self._device_resolved = False

        self.clip_model: Any = None
        self.preprocess: Any = None
        self.aes_model: Any = None
        self.text_features: Any = None
        self.eye_text_features: Any = None
        self.text_features_np: np.ndarray | None = None
        self.eye_text_features_np: np.ndarray | None = None
        self._clip_loaded = False

        self.face_detector: Any = None
        self._yunet_loaded = False

        self.yolo_model: Any = None
        self._yolo_loaded = False

    def _resolve_device(self) -> str:
        if self._device_resolved:
            return self.device
        import torch

        if self._requested_device:
            self.device = self._requested_device
        else:
            self.device = (
                "mps"
                if torch.backends.mps.is_available()
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
        accel_desc = (
            "Apple Silicon MPS acceleration"
            if self.device == "mps"
            else ("CUDA acceleration" if self.device == "cuda" else "CPU mode")
        )
        print(f"Active compute device: {self.device.upper()} ({accel_desc})")
        self._device_resolved = True
        return self.device

    def ensure_clip_loaded(self) -> None:
        """Load OpenCLIP ViT-L-14 and LAION Aesthetic V2 on first need."""
        if self._clip_loaded:
            return

        import open_clip
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        device = self._resolve_device()
        weights_dir = self.cfg.resolved_weights_dir()

        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.clip_model.eval()

        class AestheticPredictor(nn.Module):
            def __init__(self, input_size: int = 768) -> None:
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(input_size, 1024),
                    nn.Dropout(0.2),
                    nn.Linear(1024, 128),
                    nn.Dropout(0.2),
                    nn.Linear(128, 64),
                    nn.Dropout(0.1),
                    nn.Linear(64, 16),
                    nn.Linear(16, 1),
                )

            def forward(self, x: Any) -> Any:
                return self.layers(x)

        aes_weights_path = os.path.join(weights_dir, AES_WEIGHTS_FILENAME)
        if not os.path.exists(aes_weights_path):
            print("Downloading LAION Aesthetic V2 weights...")
            urllib.request.urlretrieve(AES_WEIGHTS_URL, aes_weights_path)

        self.aes_model = AestheticPredictor().to(device)
        self.aes_model.load_state_dict(
            torch.load(aes_weights_path, map_location=device, weights_only=True)
        )
        self.aes_model.eval()

        with torch.no_grad():
            text_tokens = tokenizer(SCENE_PROMPTS).to(device)
            self.text_features = F.normalize(
                self.clip_model.encode_text(text_tokens), dim=-1
            )
            eye_tokens = tokenizer(EYE_PROMPTS).to(device)
            self.eye_text_features = F.normalize(
                self.clip_model.encode_text(eye_tokens), dim=-1
            )
            self.text_features_np = self.text_features.cpu().numpy().astype(np.float32)
            self.eye_text_features_np = (
                self.eye_text_features.cpu().numpy().astype(np.float32)
            )

        self._clip_loaded = True

    def ensure_yunet_loaded(self) -> None:
        """Load OpenCV YuNet face detector on first need."""
        if self._yunet_loaded:
            return
        weights_dir = self.cfg.resolved_weights_dir()
        yunet_path = os.path.join(weights_dir, YUNET_FILENAME)
        if not os.path.exists(yunet_path) or os.path.getsize(yunet_path) < 10_000:
            print("Downloading OpenCV YuNet face detection model...")
            urllib.request.urlretrieve(YUNET_URL, yunet_path)

        self.face_detector = cv2.FaceDetectorYN.create(
            yunet_path,
            "",
            (320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._yunet_loaded = True

    def ensure_yolo_loaded(self) -> None:
        """Load Ultralytics YOLO11n wildlife detector on first need."""
        if self._yolo_loaded:
            return
        from ultralytics import YOLO

        self._resolve_device()
        weights_dir = self.cfg.resolved_weights_dir()
        yolo_path = os.path.join(weights_dir, YOLO_FILENAME)
        self.yolo_model = YOLO(yolo_path if os.path.exists(yolo_path) else YOLO_FILENAME)
        self._yolo_loaded = True

    def ensure_loaded(self) -> None:
        """Eagerly load all four models."""
        self.ensure_clip_loaded()
        self.ensure_yunet_loaded()
        self.ensure_yolo_loaded()

    def get_text_features_np(
        self, cache: FeatureCache | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (scene_text_features_np, eye_text_features_np), reusing cache when available."""
        if cache is not None:
            cached_scene = cache.get_prompt_features(SCENE_PROMPTS)
            cached_eye = cache.get_prompt_features(EYE_PROMPTS)
            if cached_scene is not None and cached_eye is not None:
                return cached_scene, cached_eye

        self.ensure_clip_loaded()
        assert self.text_features_np is not None and self.eye_text_features_np is not None
        if cache is not None:
            cache.put_prompt_features(SCENE_PROMPTS, self.text_features_np)
            cache.put_prompt_features(EYE_PROMPTS, self.eye_text_features_np)
        return self.text_features_np, self.eye_text_features_np

    def encode_image_batch(
        self, pil_images: list[Image.Image]
    ) -> tuple[np.ndarray, list[float]]:
        """Encode a batch of PIL images into normalized 768-dim CLIP features and LAION aesthetic scores."""
        self.ensure_clip_loaded()
        import torch
        import torch.nn.functional as F

        tensors = torch.stack([self.preprocess(img) for img in pil_images], dim=0).to(
            self.device
        )
        with torch.no_grad():
            feats = F.normalize(self.clip_model.encode_image(tensors), dim=-1)
            aes_scores = self.aes_model(feats).squeeze(-1)
            if aes_scores.ndim == 0:
                aes_list = [float(aes_scores.item())]
            else:
                aes_list = [float(v) for v in aes_scores.cpu().tolist()]
            feats_np = feats.cpu().numpy().astype(np.float32)
        return feats_np, aes_list

    def encode_full_image(self, pil_img: Image.Image) -> tuple[float, list[float]]:
        """Return (aes_score, 4-way scene_probs) for a single preview image."""
        feats_np, aes_list = self.encode_image_batch([pil_img])
        assert self.text_features_np is not None
        logits = (feats_np[0] @ self.text_features_np.T) * 100.0
        return aes_list[0], softmax_1d(logits)

    def detect_all_animals_raw(
        self,
        cv_img: np.ndarray,
        conf_floor: float,
        crete_ksize: int,
    ) -> list[dict[str, Any]]:
        """Run YOLO11n across ALL_ANIMAL_CLASSES and precompute 10%-padded ROI Crete blur on each box."""
        self.ensure_yolo_loaded()
        img_h, img_w = cv_img.shape[:2]
        total_area = float(img_w * img_h)
        if total_area <= 0:
            return []

        preds = self.yolo_model.predict(
            source=cv_img,
            imgsz=self.cfg.yolo_imgsz,
            conf=conf_floor,
            classes=sorted(ALL_ANIMAL_CLASSES),
            device=self.device,
            verbose=False,
        )
        if not preds or preds[0].boxes is None or len(preds[0].boxes) == 0:
            return []

        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)

        boxes = preds[0].boxes
        detections: list[dict[str, Any]] = []
        for xyxy, cls_id, conf_val in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            boxes.conf.cpu().numpy(),
        ):
            cls_int = int(cls_id)
            if cls_int not in ALL_ANIMAL_CLASSES:
                continue
            x1 = max(0.0, float(xyxy[0]))
            y1 = max(0.0, float(xyxy[1]))
            x2 = min(float(img_w), float(xyxy[2]))
            y2 = min(float(img_h), float(xyxy[3]))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_ratio = (bw * bh) / total_area
            if area_ratio <= 0:
                continue

            pad_x = bw * 0.10
            pad_y = bh * 0.10
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(img_w, int(round(x2 + pad_x)))
            cy2 = min(img_h, int(round(y2 + pad_y)))
            roi_raw = gray[cy1:cy2, cx1:cx2]
            roi_valid = bool(roi_raw.size > 0 and min(roi_raw.shape[:2]) >= crete_ksize)
            blur_raw = (
                compute_crete_blur_score(roi_raw, kernel_size=crete_ksize)
                if roi_valid
                else None
            )
            blur_low = (
                compute_crete_blur_score(
                    denoised[cy1:cy2, cx1:cx2], kernel_size=crete_ksize
                )
                if roi_valid
                else None
            )

            detections.append(
                {
                    "cls_id": cls_int,
                    "conf": float(conf_val),
                    "xyxy": (x1, y1, x2, y2),
                    "area_ratio": area_ratio,
                    "roi_valid": roi_valid,
                    "roi_blur_raw": blur_raw,
                    "roi_blur_lowlight": blur_low,
                }
            )
        return detections

    def detect_animal_box(
        self,
        cv_img: np.ndarray,
        allowed_classes: set[int],
        min_area_ratio: float = 0.0005,
        max_area_ratio: float | None = None,
    ) -> tuple[float, float, float, float] | None:
        """Run uncached YOLO11n detection and return the largest valid animal bounding box."""
        raw_dets = self.detect_all_animals_raw(
            cv_img,
            conf_floor=self.cfg.yolo_conf,
            crete_ksize=self.cfg.crete_kernel_size,
        )
        candidates = [
            d
            for d in raw_dets
            if d["cls_id"] in allowed_classes
            and d["conf"] >= self.cfg.yolo_conf
            and d["area_ratio"] > min_area_ratio
            and (max_area_ratio is None or d["area_ratio"] < max_area_ratio)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d["area_ratio"])["xyxy"]

    def encode_face_crop_feature(
        self,
        cv_img: np.ndarray,
        best_face: np.ndarray | list[float],
    ) -> np.ndarray | None:
        """Crop 15%-padded face region and encode its L2-normalized 768-dim CLIP embedding."""
        self.ensure_clip_loaded()
        import torch
        import torch.nn.functional as F

        img_h, img_w = cv_img.shape[:2]
        fx, fy, fw, fh = (
            float(best_face[0]),
            float(best_face[1]),
            float(best_face[2]),
            float(best_face[3]),
        )
        pad_x = fw * 0.15
        pad_y = fh * 0.15
        fx1 = max(0, int(round(fx - pad_x)))
        fy1 = max(0, int(round(fy - pad_y)))
        fx2 = min(img_w, int(round(fx + fw + pad_x)))
        fy2 = min(img_h, int(round(fy + fh + pad_y)))

        face_bgr = cv_img[fy1:fy2, fx1:fx2]
        if face_bgr.size == 0:
            return None

        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)
        face_tensor = self.preprocess(face_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            face_feat = F.normalize(self.clip_model.encode_image(face_tensor), dim=-1)
        return face_feat.squeeze(0).cpu().numpy().astype(np.float32)

    def classify_face_eye_state(
        self,
        cv_img: np.ndarray,
        best_face: np.ndarray | list[float],
    ) -> tuple[str, float | None]:
        """Crop 15%-padded face region and run 3-way CLIP competition (open / blink / sunglasses)."""
        face_feat = self.encode_face_crop_feature(cv_img, best_face)
        if face_feat is None:
            return "no_face", None
        assert self.eye_text_features_np is not None
        p_open, p_blink, p_sunglasses = softmax_1d(
            (face_feat @ self.eye_text_features_np.T) * 100.0
        )
        eye_state = classify_eye_probs(p_open, p_blink, p_sunglasses, self.cfg)
        return eye_state, p_blink

    def analyze_portrait_face(
        self, cv_img: np.ndarray
    ) -> tuple[np.ndarray | None, str, float | None]:
        """Detect largest face with YuNet and classify its eye state."""
        self.ensure_yunet_loaded()
        img_h, img_w = cv_img.shape[:2]
        self.face_detector.setInputSize((img_w, img_h))
        _, faces = self.face_detector.detect(cv_img)
        if faces is None or len(faces) == 0:
            return None, "no_face", None
        best_face = max(faces, key=lambda f: f[2] * f[3])
        eye_state, p_blink = self.classify_face_eye_state(cv_img, best_face)
        return best_face, eye_state, p_blink

    def resolve_cached_portrait(
        self,
        item: dict[str, Any],
        eye_text_features_np: np.ndarray,
        cfg: CullerConfig,
        cache: FeatureCache | None = None,
    ) -> dict[str, Any]:
        """Lazily detect/cache YuNet tight face blur + face CLIP embedding and evaluate eye state."""
        entry = item.get("cache_entry")
        ksize = cfg.crete_kernel_size
        p_cache = entry.get("portrait_cache") if entry is not None else None

        if p_cache is None or p_cache.get("crete_ksize") != ksize:
            cv_img = item.get("cv_img")
            if cv_img is None:
                cv_img = load_scaled_cv_img(item["pair_info"], cfg=cfg)
            self.ensure_yunet_loaded()
            img_h, img_w = cv_img.shape[:2]
            self.face_detector.setInputSize((img_w, img_h))
            _, faces = self.face_detector.detect(cv_img)

            if faces is None or len(faces) == 0:
                p_cache = {"crete_ksize": ksize, "has_face": False}
            else:
                best_face = max(faces, key=lambda f: f[2] * f[3])
                face_feat = self.encode_face_crop_feature(cv_img, best_face)
                if face_feat is None:
                    p_cache = {"crete_ksize": ksize, "has_face": False}
                else:
                    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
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

                    roi_raw = gray[fy1:fy2, fx1:fx2]
                    roi_valid = bool(
                        roi_raw.size > 0 and min(roi_raw.shape[:2]) >= ksize
                    )
                    p_cache = {
                        "crete_ksize": ksize,
                        "has_face": roi_valid,
                        "face_feat": face_feat if roi_valid else None,
                        "face_blur_raw": (
                            compute_crete_blur_score(roi_raw, kernel_size=ksize)
                            if roi_valid
                            else None
                        ),
                        "face_blur_lowlight": (
                            compute_crete_blur_score(
                                denoised[fy1:fy2, fx1:fx2], kernel_size=ksize
                            )
                            if roi_valid
                            else None
                        ),
                    }

            if entry is not None:
                entry["portrait_cache"] = p_cache
                if cache is not None:
                    cache.mark_dirty()

        if not p_cache.get("has_face") or p_cache.get("face_feat") is None:
            return {"has_face": False, "eye_state": "no_face", "p_blink": None, "blur_score": None}

        p_open, p_blink, p_sunglasses = softmax_1d(
            (p_cache["face_feat"] @ eye_text_features_np.T) * 100.0
        )
        eye_state = classify_eye_probs(p_open, p_blink, p_sunglasses, cfg)
        blur_val = (
            p_cache["face_blur_lowlight"]
            if item["is_low_light"]
            else p_cache["face_blur_raw"]
        )
        return {
            "has_face": True,
            "eye_state": eye_state,
            "p_blink": p_blink,
            "blur_score": float(blur_val),
        }


def _decode_and_precompute_cpu(
    stem: str,
    pair_info: dict[str, list[str]],
    fingerprint: tuple[tuple[str, int, int], ...],
    cfg: CullerConfig,
) -> dict[str, Any]:
    """Worker task: decode preview + EXIF and precompute pHash, histogram, and day/night Crete grids."""
    pil_img, exif_info = load_preview_and_exif(pair_info, cfg=cfg)
    phash_hex = str(imagehash.phash(pil_img))

    w, h = pil_img.size
    scale = min(1.0, 1024.0 / max(w, h))
    resized = (
        pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        if scale < 1.0
        else pil_img
    )
    cv_img = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    ksize = cfg.crete_kernel_size
    grid_sz = cfg.crete_grid_size
    gray_hist = compute_gray_histogram(gray)

    return {
        "stem": stem,
        "pair_info": pair_info,
        "fingerprint": fingerprint,
        "pil_img": pil_img,
        "cv_img": cv_img,
        "exif_info": exif_info,
        "phash_hex": phash_hex,
        "gray_hist": gray_hist,
        "global_blur_raw": compute_crete_blur_score(gray, kernel_size=ksize),
        "grid_blur_raw": compute_sorted_crete_grid(gray, grid=grid_sz, kernel_size=ksize),
        "global_blur_lowlight": compute_crete_blur_score(denoised, kernel_size=ksize),
        "grid_blur_lowlight": compute_sorted_crete_grid(
            denoised, grid=grid_sz, kernel_size=ksize
        ),
    }


def _hydrate_item_from_entry(
    stem: str,
    pair_info: dict[str, list[str]],
    entry: dict[str, Any],
    scene_text_features_np: np.ndarray,
    cfg: CullerConfig,
    cv_img: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct runtime shot dictionary from a cached feature entry under the active CullerConfig."""
    eq_focal_mm = resolve_eq_focal_mm(
        entry.get("focal_35mm_exif"),
        entry.get("phys_focal_mm"),
        crop_factor=cfg.aps_c_crop_factor,
    )
    mean_brightness, overexposed_ratio = exposure_metrics_from_histogram(
        entry["gray_hist"],
        overexposed_pixel_value=cfg.overexposed_pixel_value,
    )
    iso = entry.get("iso")
    exposure_time = entry.get("exposure_time")
    is_low_light, is_long_exposure = evaluate_environment_flags(
        mean_brightness, overexposed_ratio, iso, exposure_time, cfg=cfg
    )

    scene_probs = softmax_1d((entry["img_feat"] @ scene_text_features_np.T) * 100.0)
    raw_scene, raw_reason = detect_single_shot_scene(scene_probs)

    return {
        "stem": stem,
        "pair_info": pair_info,
        "cache_entry": entry,
        "files": pair_info["raw"] + pair_info["jpg"],
        "has_raw": len(pair_info["raw"]) > 0,
        "cv_img": cv_img,
        "phash": imagehash.hex_to_hash(entry["phash_hex"]),
        "aes_score": float(entry["aes_score"]),
        "brightness": mean_brightness,
        "overexposed_ratio": overexposed_ratio,
        "is_low_light": is_low_light,
        "is_long_exposure": is_long_exposure,
        "iso": iso,
        "eq_focal_mm": eq_focal_mm,
        "timestamp": entry.get("timestamp"),
        "exposure_time": exposure_time,
        "scene_probs": scene_probs,
        "p_portrait": round(scene_probs[0], 3),
        "p_wildlife": round(scene_probs[1], 3),
        "p_landscape": round(scene_probs[2], 3),
        "p_arch": round(scene_probs[3], 3),
        "eye_state": "n/a",
        "p_blink": None,
        "raw_scene": raw_scene,
        "raw_reason": raw_reason,
        "cluster_id": None,
        "mode": None,
        "mode_reason": None,
        "animal_box": None,
        "animal_det": None,
        "has_animal_box": False,
        "is_telephoto_rescued": False,
    }


def extract_all_shot_features(
    pairs: dict[str, dict[str, list[str]]],
    model_mgr: ModelManager,
    cfg: CullerConfig | None = None,
    cache: FeatureCache | None = None,
    show_progress: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], dict[str, int]]:
    """Extract or load cached Stage 1 features using parallel image decoding and batched CLIP inference."""
    cfg = cfg or model_mgr.cfg
    raw_items: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []

    hit_records: list[tuple[str, dict[str, list[str]], dict[str, Any]]] = []
    miss_tasks: list[tuple[str, dict[str, list[str]], tuple[tuple[str, int, int], ...]]] = []

    for stem, info in pairs.items():
        try:
            fp = compute_pair_fingerprint(info)
        except OSError as exc:
            failed.append((stem, str(exc)))
            print(f"\n[SKIP] Failed to stat {stem}: {exc}")
            continue

        cached_entry = (
            cache.get_valid_entry(
                stem,
                fp,
                crete_kernel_size=cfg.crete_kernel_size,
                crete_grid_size=cfg.crete_grid_size,
            )
            if cache is not None
            else None
        )
        if cached_entry is not None:
            hit_records.append((stem, info, cached_entry))
        else:
            miss_tasks.append((stem, info, fp))

    if miss_tasks:
        model_mgr.ensure_clip_loaded()

    scene_text_np, _ = model_mgr.get_text_features_np(cache=cache)

    for stem, info, entry in hit_records:
        raw_items.append(
            _hydrate_item_from_entry(stem, info, entry, scene_text_np, cfg=cfg)
        )

    if miss_tasks:
        batch_size = max(1, int(cfg.clip_batch_size))
        workers = max(1, min(int(cfg.io_workers), batch_size))
        pbar = (
            tqdm(
                total=len(miss_tasks),
                desc="1/3 Tokenizing",
                dynamic_ncols=True,
            )
            if show_progress
            else None
        )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(miss_tasks), batch_size):
                chunk = miss_tasks[start:start + batch_size]
                futures = [
                    (
                        stem,
                        info,
                        pool.submit(_decode_and_precompute_cpu, stem, info, fp, cfg),
                    )
                    for stem, info, fp in chunk
                ]

                decoded_chunk: list[dict[str, Any]] = []
                for stem, _, fut in futures:
                    try:
                        decoded_chunk.append(fut.result())
                    except Exception as exc:
                        failed.append((stem, str(exc)))
                        print(f"\n[SKIP] Failed to process {stem}: {exc}")
                        if pbar is not None:
                            pbar.update(1)

                if not decoded_chunk:
                    continue

                pil_batch = [d["pil_img"] for d in decoded_chunk]
                feats_np, aes_scores = model_mgr.encode_image_batch(pil_batch)

                for d, feat_vec, aes_val in zip(decoded_chunk, feats_np, aes_scores):
                    exif_info = d["exif_info"]
                    entry = {
                        "fingerprint": d["fingerprint"],
                        "crete_kernel_size": cfg.crete_kernel_size,
                        "crete_grid_size": cfg.crete_grid_size,
                        "phash_hex": d["phash_hex"],
                        "img_feat": feat_vec,
                        "aes_score": float(aes_val),
                        "gray_hist": d["gray_hist"],
                        "global_blur_raw": d["global_blur_raw"],
                        "grid_blur_raw": d["grid_blur_raw"],
                        "global_blur_lowlight": d["global_blur_lowlight"],
                        "grid_blur_lowlight": d["grid_blur_lowlight"],
                        "focal_35mm_exif": exif_info.get("focal_35mm_exif"),
                        "phys_focal_mm": exif_info.get("phys_focal_mm"),
                        "iso": exif_info.get("iso"),
                        "timestamp": exif_info.get("timestamp"),
                        "exposure_time": exif_info.get("exposure_time"),
                    }
                    if cache is not None:
                        cache.put_entry(d["stem"], entry)
                    raw_items.append(
                        _hydrate_item_from_entry(
                            d["stem"],
                            d["pair_info"],
                            entry,
                            scene_text_np,
                            cfg=cfg,
                            cv_img=d["cv_img"],
                        )
                    )
                    d["pil_img"] = None

                if pbar is not None:
                    pbar.update(len(decoded_chunk))

        if pbar is not None:
            pbar.close()

        if cache is not None:
            cache.save()

    cache_stats = {"hits": len(hit_records), "misses": len(miss_tasks)}
    return raw_items, failed, cache_stats


def extract_shot_features(
    stem: str,
    pair_info: dict[str, list[str]],
    model_mgr: ModelManager,
    cfg: CullerConfig | None = None,
) -> dict[str, Any]:
    """Single-shot feature extraction wrapper preserved for direct API callers."""
    cfg = cfg or model_mgr.cfg
    items, failed, _ = extract_all_shot_features(
        {stem: pair_info},
        model_mgr=model_mgr,
        cfg=cfg,
        cache=None,
        show_progress=False,
    )
    if failed:
        raise RuntimeError(failed[0][1])
    return items[0]


def _select_cached_or_detect_animal(
    item: dict[str, Any],
    model_mgr: ModelManager,
    allowed_classes: set[int],
    min_area_ratio: float,
    max_area_ratio: float | None,
    cfg: CullerConfig,
    cache: FeatureCache | None = None,
) -> dict[str, Any] | None:
    """Return largest matching animal detection dict, populating entry['yolo_cache'] on demand."""
    entry = item.get("cache_entry")
    ksize = cfg.crete_kernel_size
    conf_floor = min(cfg.yolo_conf, 0.25)

    yolo_cache = entry.get("yolo_cache") if entry is not None else None
    cache_valid = (
        yolo_cache is not None
        and yolo_cache.get("imgsz") == cfg.yolo_imgsz
        and yolo_cache.get("conf_floor", 1.0) <= cfg.yolo_conf + 1e-9
        and yolo_cache.get("crete_ksize") == ksize
    )

    if not cache_valid:
        cv_img = item.get("cv_img")
        if cv_img is None:
            cv_img = load_scaled_cv_img(item["pair_info"], cfg=cfg)
        detections = model_mgr.detect_all_animals_raw(
            cv_img,
            conf_floor=conf_floor,
            crete_ksize=ksize,
        )
        yolo_cache = {
            "imgsz": cfg.yolo_imgsz,
            "conf_floor": conf_floor,
            "crete_ksize": ksize,
            "detections": detections,
        }
        if entry is not None:
            entry["yolo_cache"] = yolo_cache
            if cache is not None:
                cache.mark_dirty()

    candidates = [
        d
        for d in yolo_cache["detections"]
        if d["cls_id"] in allowed_classes
        and d["conf"] >= cfg.yolo_conf
        and d["area_ratio"] > min_area_ratio
        and (max_area_ratio is None or d["area_ratio"] < max_area_ratio)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d["area_ratio"])


def assign_group_scenes_and_yolo(
    clusters: list[list[dict[str, Any]]],
    model_mgr: ModelManager,
    cfg: CullerConfig | None = None,
    cache: FeatureCache | None = None,
    show_progress: bool = True,
) -> None:
    """Stage 2: burst-group majority scene voting and targeted high-res YOLO11n wildlife detection."""
    cfg = cfg or model_mgr.cfg
    prob_key_map = {
        SCENE_PORTRAIT: "p_portrait",
        SCENE_WILDLIFE: "p_wildlife",
        SCENE_LANDSCAPE: "p_landscape",
        SCENE_ARCHITECTURE: "p_arch",
    }

    iterable = (
        tqdm(clusters, desc="2/3 Scene & YOLO", dynamic_ncols=True)
        if show_progress
        else clusters
    )

    for group in iterable:
        vote_counts = Counter(x["raw_scene"] for x in group)
        group_scene = max(
            vote_counts.keys(),
            key=lambda s: (vote_counts[s], sum(x[prob_key_map[s]] for x in group)),
        )
        vote_prefix = (
            f"Group vote [{group_scene} {vote_counts[group_scene]}/{len(group)}]"
            if len(group) > 1
            else ""
        )

        has_super_telephoto = any(
            x["eq_focal_mm"] is not None
            and x["eq_focal_mm"] >= cfg.telephoto_rescue_eq_focal_mm
            for x in group
        )

        # Case A: Super-telephoto landscape/architecture rescue for small distant wildlife (0.05% ~ 4% area)
        if group_scene in (SCENE_LANDSCAPE, SCENE_ARCHITECTURE) and has_super_telephoto:
            rescue_dets = [
                _select_cached_or_detect_animal(
                    x,
                    model_mgr=model_mgr,
                    allowed_classes=WILDLIFE_RESCUE_CLASSES,
                    min_area_ratio=cfg.yolo_min_area_ratio,
                    max_area_ratio=cfg.yolo_rescue_max_area_ratio,
                    cfg=cfg,
                    cache=cache,
                )
                for x in group
            ]
            hit_count = sum(1 for d in rescue_dets if d is not None)
            if hit_count >= 1:
                orig_scene = group_scene
                group_scene = SCENE_WILDLIFE
                rescue_reason = (
                    f"Telephoto (>={cfg.telephoto_rescue_eq_focal_mm:.0f}mm) YOLO wildlife rescue "
                    f"({hit_count}/{len(group)}, initial:{orig_scene})"
                )
                for x, det in zip(group, rescue_dets):
                    x["mode"] = group_scene
                    x["animal_det"] = det
                    x["animal_box"] = det["xyxy"] if det is not None else None
                    x["has_animal_box"] = det is not None
                    x["is_telephoto_rescued"] = True
                    x["mode_reason"] = rescue_reason
                continue

        # Case B: CLIP-voted wildlife group -> locate primary animal bounding box
        if group_scene == SCENE_WILDLIFE:
            for x in group:
                det = _select_cached_or_detect_animal(
                    x,
                    model_mgr=model_mgr,
                    allowed_classes=ALL_ANIMAL_CLASSES,
                    min_area_ratio=cfg.yolo_min_area_ratio,
                    max_area_ratio=None,
                    cfg=cfg,
                    cache=cache,
                )
                x["mode"] = group_scene
                x["animal_det"] = det
                x["animal_box"] = det["xyxy"] if det is not None else None
                x["has_animal_box"] = det is not None
                x["mode_reason"] = (
                    f"{vote_prefix} | {x['raw_reason']}" if vote_prefix else x["raw_reason"]
                )
        else:
            for x in group:
                x["mode"] = group_scene
                x["animal_det"] = None
                x["animal_box"] = None
                x["has_animal_box"] = False
                x["mode_reason"] = (
                    f"{vote_prefix} | {x['raw_reason']}" if vote_prefix else x["raw_reason"]
                )
