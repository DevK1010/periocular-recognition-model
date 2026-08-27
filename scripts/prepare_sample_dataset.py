"""Download a small labeled face dataset for quick local training."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare sample training data from LFW subset.")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--people", type=int, default=5, help="Number of identities to export")
    parser.add_argument("--images-per-person", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    dataset = fetch_lfw_people(
        min_faces_per_person=args.images_per_person,
        resize=0.5,
        color=True,
        download_if_missing=True,
    )
    images = dataset.images
    targets = dataset.target
    names = dataset.target_names

    selected = names[: args.people]
    print(f"Exporting {len(selected)} identities to {args.output}")

    for person_idx, person_name in enumerate(selected):
        person_dir = args.output / person_name.replace(" ", "_")
        person_dir.mkdir(parents=True, exist_ok=True)
        person_images = images[targets == person_idx]
        for image_idx, face in enumerate(person_images[: args.images_per_person]):
            rgb = (face * 255).astype(np.uint8)
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            out_path = person_dir / f"{image_idx:02d}.jpg"
            cv2.imwrite(str(out_path), bgr)
        print(f"  {person_name}: {min(len(person_images), args.images_per_person)} images")

    print("Done. Train with: python -m src.train")


if __name__ == "__main__":
    main()
