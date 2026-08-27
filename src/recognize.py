from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from src.config_utils import load_config
from src.face_utils import PeriocularExtractor
from src.model import PeriocularEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recognize a person from periocular features.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--image", type=Path, default=None, help="Query face image")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--webcam", action="store_true", help="Use webcam instead of --image")
    args = parser.parse_args()
    if not args.webcam and args.image is None:
        parser.error("Either --image or --webcam must be provided.")
    return args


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
        raise SystemExit(
            f"Gallery not found at {gallery_path}. Run src/enroll.py first."
        )
    with gallery_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def match_identity(
    query_embedding: np.ndarray,
    gallery: Dict[str, List[List[float]]],
) -> Tuple[str, float]:
    best_name = "unknown"
    best_score = -1.0
    for identity, vectors in gallery.items():
        for vector in vectors:
            score = cosine_similarity(query_embedding, np.asarray(vector, dtype=np.float32))
            if score > best_score:
                best_score = score
                best_name = identity
    return best_name, best_score


def recognize_frame(
    frame_bgr: np.ndarray,
    encoder: PeriocularEncoder,
    extractor: PeriocularExtractor,
    gallery: Dict[str, List[List[float]]],
    device: torch.device,
    threshold: float,
) -> Tuple[str, float, np.ndarray | None]:
    crop = extractor.extract_or_fallback(frame_bgr)

    tensor = preprocess_crop(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = encoder(tensor).squeeze(0).cpu().numpy()

    identity, score = match_identity(embedding, gallery)
    if score < threshold:
        identity = "unknown"
    return identity, score, crop


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = choose_device(args.device)
    threshold = float(args.threshold or config["recognition"]["threshold"])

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
    gallery_path = Path(config["recognition"]["gallery_path"]) / "embeddings.json"
    gallery = load_gallery(gallery_path)

    if args.webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise SystemExit("Could not open webcam.")

        print("Press q to quit webcam recognition.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            identity, score, _ = recognize_frame(
                frame, encoder, extractor, gallery, device, threshold
            )
            label = f"{identity} ({score:.2f})"
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("Periocular Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    image_bgr = cv2.imread(str(args.image))
    if image_bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")

    identity, score, crop = recognize_frame(
        image_bgr, encoder, extractor, gallery, device, threshold
    )
    print(f"Prediction: {identity}")
    print(f"Similarity score: {score:.4f}")
    print(f"Threshold: {threshold:.4f}")

    if crop is not None:
        preview_path = Path("outputs") / "last_query_eyes.jpg"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(f"Saved extracted eye region to {preview_path}")


if __name__ == "__main__":
    main()
