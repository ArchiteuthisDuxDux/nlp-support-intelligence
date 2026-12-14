from pathlib import Path

import numpy as np
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]

TRAIN_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_train_minilm.npy"
)

CENTROIDS_PATH = (
    ROOT / "data" / "knowledge_base_centroids.npy"
)


# =========================
# Load dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

train_labels = np.array(
    dataset["train"]["label"]
)

label_names = (
    dataset["train"]
    .features["label"]
    .names
)


# =========================
# Load train embeddings
# =========================

train_embeddings = np.load(
    TRAIN_EMBEDDINGS_PATH
)

print(
    "Train embeddings:",
    train_embeddings.shape,
)


# =========================
# Build intent centroids
# =========================

centroids = []


for label_id in range(len(label_names)):

    mask = train_labels == label_id

    class_embeddings = train_embeddings[
        mask
    ]

    centroid = class_embeddings.mean(
        axis=0
    )

    # Normalize centroid
    centroid = centroid / np.linalg.norm(
        centroid
    )

    centroids.append(
        centroid
    )


centroids = np.stack(
    centroids
)


# =========================
# Save
# =========================

np.save(
    CENTROIDS_PATH,
    centroids,
)

print(
    "Centroids shape:",
    centroids.shape,
)

print(
    "Saved:",
    CENTROIDS_PATH,
)