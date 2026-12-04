from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog

FEATURE_SPEC: dict[str, Any] = {
    "version": 1,
    "orientation": "Pillow ImageOps.exif_transpose",
    "image_size": [128, 128],
    "color_mode": "grayscale",
    "resize": "Pillow LANCZOS; aspect ratio is resized to a fixed square",
    "pixel_range": [0.0, 1.0],
    "feature_order": [
        "HOG feature vector",
        "brightness mean",
        "brightness standard deviation",
        "brightness percentiles p10, p50, p90",
        "16-bin brightness histogram normalized by pixel count",
    ],
    "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "transform_sqrt": False,
        "feature_vector": True,
    },
    "brightness": {
        "statistics": ["mean", "std", "p10", "p50", "p90"],
        "histogram_bins": 16,
        "histogram_range": [0.0, 1.0],
    },
}

Image.MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_BYTES = 15 * 1024 * 1024


def decode_image(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise ValueError("이미지 파일이 비어 있습니다.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("이미지 크기는 15 MB 이하여야 합니다.")
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("읽을 수 없는 이미지입니다. JPG 또는 PNG 파일을 선택하세요.") from exc


def extract_features(image: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(image).resize(
        tuple(FEATURE_SPEC["image_size"]), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    hog_features = hog(
        pixels,
        orientations=FEATURE_SPEC["hog"]["orientations"],
        pixels_per_cell=tuple(FEATURE_SPEC["hog"]["pixels_per_cell"]),
        cells_per_block=tuple(FEATURE_SPEC["hog"]["cells_per_block"]),
        block_norm=FEATURE_SPEC["hog"]["block_norm"],
        transform_sqrt=FEATURE_SPEC["hog"]["transform_sqrt"],
        feature_vector=FEATURE_SPEC["hog"]["feature_vector"],
    )
    brightness = np.asarray(
        [
            pixels.mean(),
            pixels.std(),
            *np.percentile(pixels, [10, 50, 90]).tolist(),
            *np.histogram(
                pixels,
                bins=FEATURE_SPEC["brightness"]["histogram_bins"],
                range=tuple(FEATURE_SPEC["brightness"]["histogram_range"]),
                density=False,
            )[0].astype(np.float32).tolist(),
        ],
        dtype=np.float32,
    )
    brightness[5:] /= pixels.size
    return np.concatenate((hog_features.astype(np.float32), brightness))


def extract_file_features(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    return extract_features(image)


def load_model_bundle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"학습 모델을 찾을 수 없습니다: {path}. `python train.py`를 먼저 실행하세요."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError("지원하지 않는 모델 파일 형식입니다.")
    if bundle.get("feature_spec") != FEATURE_SPEC:
        raise ValueError("모델과 앱의 전처리 규격이 일치하지 않습니다.")
    return bundle


def predict_image(image: Image.Image, bundle: dict[str, Any]) -> dict[str, Any]:
    features = extract_features(image).reshape(1, -1)
    scaled = bundle["scaler"].transform(features)
    margin = float(bundle["classifier"].decision_function(scaled)[0])
    threshold = float(bundle["threshold"])
    label = int(margin >= threshold)
    return {
        "label": label,
        "label_name": "불량" if label else "정상",
        "defect_margin": margin,
        "threshold": threshold,
        "score_type": "raw_decision_margin",
        "score_notice": "모델의 원시 결정 점수이며 정확도·확률·신뢰도가 아닙니다.",
    }
