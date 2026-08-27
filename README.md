# Periocular Recognition (Mask-Robust)

Recognize people from their **eye region** even when the lower face is covered by a mask.

This project trains a metric-learning model on periocular crops (eyes + eyebrows) using **ArcFace loss**, with augmentations that simulate masked faces during training.

## How it works

1. **Face detection** — OpenCV Haar cascade finds the face bounding box.
2. **Periocular crop** — The upper ~58% of the face is extracted (eyes/brows), ignoring mouth/nose covered by masks.
3. **Embedding model** — MobileNetV3 produces a 512-D identity vector.
4. **Gallery matching** — Cosine similarity against enrolled embeddings.

```mermaid
flowchart LR
  A[Input image] --> B[Face detection]
  B --> C[Eye region crop]
  C --> D[Encoder]
  D --> E[Embedding]
  E --> F[Gallery match]
  F --> G[Identity]
```

## Quick start

```powershell
cd C:\Users\user\Projects\periocular-recognition
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1) Prepare training data

Organize photos by person:

```text
data/raw/
  alice/
    01.jpg
    02.jpg
  bob/
    01.jpg
    02.jpg
```

Or download a sample dataset (requires internet):

```powershell
python scripts/prepare_sample_dataset.py
```

If downloads are slow/offline, generate a local demo dataset:

```powershell
python scripts/create_local_sample_data.py
```

Use masked and unmasked photos for best results.

### 2) Train

```powershell
python -m src.train
```

Model checkpoint: `checkpoints/best_model.pt`

### 3) Enroll identities

```powershell
python -m src.enroll --identity alice --images data/raw/alice/01.jpg data/raw/alice/02.jpg
python -m src.enroll --identity bob --images data/raw/bob/01.jpg
```

### 4) Recognize

```powershell
python -m src.recognize --image path/to/masked_or_unmasked_face.jpg
python -m src.recognize --webcam
```

## Tips for masked recognition

- Enroll using **both masked and unmasked** photos when possible.
- Capture eyes clearly (good lighting, minimal blur).
- Add 3–10 images per person for robust embeddings.
- Tune `recognition.threshold` in `config.yaml` (default `0.58`).

## Project layout

```text
src/
  face_utils.py    # Periocular extraction
  dataset.py       # Dataset + mask-style augmentations
  model.py         # Encoder + ArcFace
  train.py         # Training CLI
  enroll.py        # Gallery enrollment
  recognize.py     # Image/webcam inference
scripts/
  prepare_sample_dataset.py
config.yaml
```

## Limitations

- This is a **local research/demo pipeline**, not production-grade biometric security.
- Accuracy depends heavily on dataset quality, pose, and lighting.
- Very similar-looking people or extreme angles can cause false matches.
