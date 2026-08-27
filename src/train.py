from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.config_utils import load_config
from src.dataset import PeriocularDataset, collect_samples
from src.model import PeriocularRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train periocular recognition model.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model: PeriocularRecognizer, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        embeddings = model.encoder(images)
        weight = torch.nn.functional.normalize(model.arcface.weight, dim=1)
        logits = torch.nn.functional.linear(embeddings, weight)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_dir = args.data_dir or Path(config["data"]["raw_dir"])
    checkpoint_dir = Path(config["data"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    image_paths, labels, label_to_name = collect_samples(data_dir)
    if len(label_to_name) < 2:
        raise SystemExit(
            f"Need at least 2 identities in {data_dir}. "
            "Add folders like data/raw/alice/*.jpg and data/raw/bob/*.jpg"
        )
    if len(image_paths) < 4:
        raise SystemExit("Need at least 4 images total for train/validation split.")

    img_size = int(config["model"]["img_size"])
    val_size = max(1, int(len(image_paths) * float(config["training"]["val_split"])))
    train_size = len(image_paths) - val_size
    split_generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = random_split(
        range(len(image_paths)),
        [train_size, val_size],
        generator=split_generator,
    )
    train_paths = [image_paths[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_paths = [image_paths[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]

    train_dataset = PeriocularDataset(
        train_paths,
        train_labels,
        img_size=img_size,
        augment=True,
        simulate_mask=True,
    )
    val_dataset = PeriocularDataset(
        val_paths,
        val_labels,
        img_size=img_size,
        augment=False,
        simulate_mask=False,
    )

    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
    )

    device = choose_device(args.device)
    num_classes = len(label_to_name)
    model = PeriocularRecognizer(
        num_classes=num_classes,
        backbone=config["model"]["backbone"],
        embedding_dim=int(config["model"]["embedding_dim"]),
        scale=float(config["training"]["arcface_scale"]),
        margin=float(config["training"]["arcface_margin"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(args.epochs or config["training"]["epochs"]),
    )

    epochs = int(args.epochs or config["training"]["epochs"])
    best_val_acc = 0.0
    best_path = checkpoint_dir / "best_model.pt"

    print(f"Training on {device} with {num_classes} identities and {len(image_paths)} images.")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, batch_labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            _, loss = model(images, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_acc = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}: loss={avg_loss:.4f}, val_acc={val_acc:.3f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            payload = {
                "model_state": model.encoder.state_dict(),
                "label_to_name": label_to_name,
                "config": config,
                "val_acc": val_acc,
            }
            torch.save(payload, best_path)

    metadata_path = checkpoint_dir / "label_map.json"
    from src.config_utils import save_json

    save_json(metadata_path, {str(k): v for k, v in label_to_name.items()})
    print(f"Saved best model to {best_path} (val_acc={best_val_acc:.3f})")


if __name__ == "__main__":
    main()
