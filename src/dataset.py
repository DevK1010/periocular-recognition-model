from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.face_utils import PeriocularExtractor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_identity_folders(raw_dir: Path) -> List[Tuple[str, Path]]:
    folders: List[Tuple[str, Path]] = []
    for path in sorted(raw_dir.iterdir()):
        if path.is_dir() and not path.name.startswith("."):
            folders.append((path.name, path))
    return folders


def collect_samples(raw_dir: Path) -> Tuple[List[Path], List[int], Dict[int, str]]:
    samples: List[Path] = []
    labels: List[int] = []
    label_to_name: Dict[int, str] = {}

    for label_idx, (identity, folder) in enumerate(list_identity_folders(raw_dir)):
        label_to_name[label_idx] = identity
        for image_path in sorted(folder.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(image_path)
                labels.append(label_idx)

    return samples, labels, label_to_name


class PeriocularDataset(Dataset):
    """Loads face images, extracts periocular crops, and applies mask-style augmentations."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        labels: Sequence[int],
        img_size: int = 128,
        augment: bool = False,
        simulate_mask: bool = True,
    ) -> None:
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.img_size = img_size
        self.augment = augment
        self.simulate_mask = simulate_mask
        self.extractor = PeriocularExtractor(target_size=(img_size, img_size))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image_path = self.image_paths[index]
        label = self.labels[index]
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        crop = self.extractor.extract_or_fallback(image_bgr)

        if self.augment:
            crop = self._augment(crop)

        tensor = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)
        tensor = self._normalize(tensor)
        return tensor, label

    def _augment(self, crop_rgb: np.ndarray) -> np.ndarray:
        crop = crop_rgb.copy()

        if random.random() < 0.5:
            crop = cv2.flip(crop, 1)

        if random.random() < 0.35:
            angle = random.uniform(-8, 8)
            matrix = cv2.getRotationMatrix2D(
                (self.img_size / 2, self.img_size / 2),
                angle,
                1.0,
            )
            crop = cv2.warpAffine(
                crop,
                matrix,
                (self.img_size, self.img_size),
                borderMode=cv2.BORDER_REFLECT_101,
            )

        if self.simulate_mask and random.random() < 0.7:
            crop = self._apply_synthetic_mask(crop)

        if random.random() < 0.4:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-18, 18)
            crop = np.clip(alpha * crop + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.25:
            x1 = random.randint(0, self.img_size // 4)
            y1 = random.randint(0, self.img_size // 4)
            x2 = random.randint(self.img_size * 3 // 4, self.img_size - 1)
            y2 = random.randint(self.img_size * 3 // 4, self.img_size - 1)
            crop[y1:y2, x1:x2] = random.randint(0, 40)

        return crop

    @staticmethod
    def _apply_synthetic_mask(crop_rgb: np.ndarray) -> np.ndarray:
        """Occlude lower face area on full-face inputs; harmless on eye-only crops."""
        masked = crop_rgb.copy()
        height, width = masked.shape[:2]
        y_start = int(height * 0.55)
        masked[y_start:, :] = (masked[y_start:, :] * 0.15).astype(np.uint8)
        cv2.rectangle(masked, (0, y_start), (width - 1, height - 1), (25, 25, 25), -1)
        return masked

    @staticmethod
    def _normalize(tensor: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (tensor - mean) / std
