from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PeriocularExtractor:
    """Detect faces and crop the upper periocular region (eyes + brows)."""

    target_size: Tuple[int, int] = (128, 128)
    min_detection_confidence: float = 0.5

    def __post_init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        if self._face_cascade.empty():
            raise RuntimeError("Failed to load OpenCV Haar face cascade.")

    def close(self) -> None:
        return None

    def __enter__(self) -> "PeriocularExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def extract(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return an RGB periocular crop resized to target_size, or None."""
        if image_bgr is None or image_bgr.size == 0:
            return None

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(64, 64),
        )
        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        height, width = image_bgr.shape[:2]

        pad_x = int(w * 0.12)
        pad_top = int(h * 0.18)
        eye_bottom = y + int(h * 0.58)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_top)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, eye_bottom)

        crop_bgr = image_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            return None

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_rgb = cv2.resize(crop_rgb, self.target_size, interpolation=cv2.INTER_AREA)
        return crop_rgb

    def extract_or_fallback(self, image_bgr: np.ndarray) -> np.ndarray:
        crop = self.extract(image_bgr)
        if crop is not None:
            return crop
        return self.fallback_center_crop(image_bgr)

    def fallback_center_crop(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        side = min(height, width)
        y1 = max(0, (height - side) // 4)
        x1 = (width - side) // 2
        crop = rgb[y1 : y1 + side // 2, x1 : x1 + side]
        return cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def to_tensor_input(crop_rgb: np.ndarray) -> np.ndarray:
        """Convert RGB uint8 crop to float32 CHW in [0, 1]."""
        arr = crop_rgb.astype(np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))
