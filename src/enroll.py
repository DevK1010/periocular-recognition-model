from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch

from src.config_utils import load_config, save_json
from src.face_utils import PeriocularExtractor
from src.model import PeriocularEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enroll identities into the recognition gallery.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--identity", type=str, required=True, help="Person name/id to enroll")
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        required=True,
        help="One or more face images (masked or unmasked)",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def preprocess_crop(crop_rgb: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(crop_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def load_gallery(gallery_path: Path) -> Dict[str, List[List[float]]]:
    if not gallery_path.exists():
        return {}
    import json

    with gallery_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = choose_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = checkpoint["config"]["model"]
    encoder = PeriocularEncoder(
        backbone=model_cfg["backbone"],
        embedding_dim=int(model_cfg["embedding_dim"]),
    ).to(device)
    encoder.load_state_dict(checkpoint["model_state"])
    encoder.eval()

    img_size = int(model_cfg["img_size"])
    extractor = PeriocularExtractor(target_size=(img_size, img_size))
    embeddings: List[List[float]] = []

    for image_path in args.images:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise SystemExit(f"Could not read image: {image_path}")
        crop = extractor.extract_or_fallback(image_bgr)
        tensor = preprocess_crop(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = encoder(tensor).squeeze(0).cpu().numpy()
        embeddings.append(embedding.tolist())
        print(f"Enrolled sample from {image_path}")

    gallery_path = Path(config["recognition"]["gallery_path"]) / "embeddings.json"
    gallery = load_gallery(gallery_path)
    gallery[args.identity] = embeddings
    save_json(gallery_path, gallery)
    print(f"Saved {len(embeddings)} embedding(s) for '{args.identity}' to {gallery_path}")


if __name__ == "__main__":
    main()
