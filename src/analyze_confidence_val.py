from pathlib import Path

import numpy as np
import torch
import pandas as pd

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from transformer_dataset import Banking77Dataset


ROOT = Path(__file__).resolve().parents[1]

CATBOOST_MODEL_PATH = (
    ROOT / "models" / "catboost_minilm_best.cbm"
)

TRANSFORMER_MODEL_PATH = (
    ROOT / "models" / "distilbert_banking77"
)

EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_train_minilm.npy"
)

REPORT_PATH = (
    ROOT / "reports" / "confidence_validation.csv"
)


# =========================
# Load train dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

texts = list(dataset["train"]["text"])
labels = np.array(dataset["train"]["label"])

indices = np.arange(len(labels))


# =========================
# Recreate the same validation split
# =========================

_, val_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

val_labels = labels[val_indices]

val_texts = [
    texts[int(i)]
    for i in val_indices
]

print("Validation samples:", len(val_labels))


# =========================
# CatBoost probabilities
# =========================

X_embeddings = np.load(
    EMBEDDINGS_PATH
)

X_val = X_embeddings[val_indices]


catboost = CatBoostClassifier()

catboost.load_model(
    CATBOOST_MODEL_PATH
)

cat_probs = catboost.predict_proba(
    X_val
)

print(
    "CatBoost probabilities:",
    cat_probs.shape
)


# =========================
# Transformer probabilities
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


tokenizer = AutoTokenizer.from_pretrained(
    TRANSFORMER_MODEL_PATH
)

transformer = (
    AutoModelForSequenceClassification
    .from_pretrained(
        TRANSFORMER_MODEL_PATH
    )
)

transformer.to(device)
transformer.eval()


val_tokens = tokenizer(
    val_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)

val_dataset = Banking77Dataset(
    val_tokens,
    val_labels.tolist(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
)


transformer_probs = []

with torch.no_grad():

    for batch in val_loader:

        batch.pop("labels")

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = transformer(
            **batch
        )

        probs = torch.softmax(
            outputs.logits,
            dim=1,
        )

        transformer_probs.append(
            probs.cpu().numpy()
        )


transformer_probs = np.concatenate(
    transformer_probs,
    axis=0,
)

print(
    "Transformer probabilities:",
    transformer_probs.shape
)


# =========================
# Ensemble
# =========================

CATBOOST_WEIGHT = 0.80
TRANSFORMER_WEIGHT = 0.20

ensemble_probs = (
    CATBOOST_WEIGHT * cat_probs
    + TRANSFORMER_WEIGHT * transformer_probs
)

predictions = np.argmax(
    ensemble_probs,
    axis=1,
)

confidence = np.max(
    ensemble_probs,
    axis=1,
)

correct = predictions == val_labels


# =========================
# Basic confidence statistics
# =========================

print("\nMean confidence overall:")
print(confidence.mean())

print("\nMean confidence when correct:")
print(
    confidence[correct].mean()
)

print("\nMean confidence when wrong:")
print(
    confidence[~correct].mean()
)


# =========================
# Threshold analysis
# =========================

thresholds = [
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]

rows = []


print("\nThreshold analysis")
print("-" * 75)

for threshold in thresholds:

    accepted = confidence >= threshold

    accepted_count = accepted.sum()

    coverage = accepted.mean()

    if accepted_count == 0:
        accepted_accuracy = np.nan
    else:
        accepted_accuracy = (
            predictions[accepted]
            == val_labels[accepted]
        ).mean()

    rejected_count = len(val_labels) - accepted_count

    rows.append(
        {
            "threshold": threshold,
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy,
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
        }
    )

    print(
        f"threshold={threshold:.2f} | "
        f"coverage={coverage:.4f} | "
        f"accuracy={accepted_accuracy:.4f} | "
        f"accepted={accepted_count} | "
        f"rejected={rejected_count}"
    )


# =========================
# Save results
# =========================

results = pd.DataFrame(rows)

results.to_csv(
    REPORT_PATH,
    index=False,
)

print("\nSaved to:")
print(REPORT_PATH)