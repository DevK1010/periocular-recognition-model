"""Create a small offline dataset for pipeline testing without downloads."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def draw_identity_face(seed: int, size: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (190, 170, 150), dtype=np.uint8)

    eye_y = int(size * 0.36)
    left_x = int(size * (0.30 + rng.uniform(-0.03, 0.03)))
    right_x = int(size * (0.62 + rng.uniform(-0.03, 0.03)))
    eye_w = int(size * 0.11)
    eye_h = int(size * 0.06)

    tone = int(rng.integers(20, 80))
    cv2.ellipse(canvas, (left_x, eye_y), (eye_w, eye_h), 0, 0, 360, (tone, tone, tone), -1)
    cv2.ellipse(canvas, (right_x, eye_y), (eye_w, eye_h), 0, 0, 360, (tone, tone, tone), -1)

    brow_color = (int(rng.integers(40, 90)),) * 3
    cv2.line(canvas, (left_x - eye_w, eye_y - eye_h), (left_x + eye_w, eye_y - eye_h), brow_color, 3)
    cv2.line(canvas, (right_x - eye_w, eye_y - eye_h), (right_x + eye_w, eye_y - eye_h), brow_color, 3)

    mask_y = int(size * 0.58)
    cv2.rectangle(canvas, (0, mask_y), (size - 1, size - 1), (45, 45, 45), -1)
    cv2.rectangle(canvas, (int(size * 0.18), mask_y + 20), (int(size * 0.82), size - 20), (230, 230, 230), -1)

    if rng.random() < 0.5:
        angle = rng.uniform(-6, 6)
        center = (size // 2, size // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        canvas = cv2.warpAffine(canvas, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)

    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate local sample face images.")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--people", type=int, default=4)
    parser.add_argument("--images-per-person", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for person_idx in range(args.people):
        identity = f"person_{person_idx + 1:02d}"
        person_dir = args.output / identity
        person_dir.mkdir(parents=True, exist_ok=True)
        for image_idx in range(args.images_per_person):
            seed = person_idx * 1000 + image_idx
            image = draw_identity_face(seed=seed)
            cv2.imwrite(str(person_dir / f"{image_idx:02d}.jpg"), image)
        print(f"Created {args.images_per_person} images for {identity}")

    print(f"Saved dataset to {args.output}")


if __name__ == "__main__":
    main()
