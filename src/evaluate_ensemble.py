from pathlib import Path

import numpy as np
import torch

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from transformer_dataset import Banking77Dataset


# =========================
# Paths
# =========================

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


# =========================
# Load dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

texts = dataset["train"]["text"]
labels = np.array(dataset["train"]["label"])

indices = np.arange(len(labels))


# =========================
# Same validation split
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
# Transformer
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


# =========================
# Tokenize validation
# =========================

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


# =========================
# Transformer probabilities
# =========================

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
# Sanity checks
# =========================

assert cat_probs.shape == transformer_probs.shape
assert cat_probs.shape[0] == len(val_labels)
assert cat_probs.shape[1] == 77


# =========================
# Ensemble weight search
# =========================

weights = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50, 0.65, 0.80, 1.0]

results = []

print("\n" + "=" * 80)
print("Ensemble weight search")
print("=" * 80)


for transformer_weight in weights:

    catboost_weight = 1.0 - transformer_weight

    ensemble_probs = (
        catboost_weight * cat_probs
        + transformer_weight * transformer_probs
    )

    ensemble_preds = np.argmax(
        ensemble_probs,
        axis=1,
    )

    accuracy = accuracy_score(
        val_labels,
        ensemble_preds,
    )

    macro_f1 = f1_score(
        val_labels,
        ensemble_preds,
        average="macro",
    )

    weighted_f1 = f1_score(
        val_labels,
        ensemble_preds,
        average="weighted",
    )

    results.append(
        {
            "catboost_weight": catboost_weight,
            "transformer_weight": transformer_weight,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
    )

    print(
        f"CatBoost={catboost_weight:.2f} | "
        f"Transformer={transformer_weight:.2f} | "
        f"Accuracy={accuracy:.4f} | "
        f"Macro F1={macro_f1:.4f} | "
        f"Weighted F1={weighted_f1:.4f}"
    )


# =========================
# Best ensemble
# =========================

best_result = max(
    results,
    key=lambda x: x["macro_f1"],
)

print("\n" + "=" * 80)
print("Best ensemble")
print("=" * 80)

print(
    f"CatBoost weight:    "
    f"{best_result['catboost_weight']:.2f}"
)

print(
    f"Transformer weight: "
    f"{best_result['transformer_weight']:.2f}"
)

print(
    f"Accuracy:           "
    f"{best_result['accuracy']:.4f}"
)

print(
    f"Macro F1:           "
    f"{best_result['macro_f1']:.4f}"
)

print(
    f"Weighted F1:        "
    f"{best_result['weighted_f1']:.4f}"
)

# Keep the CatBoost grid and ensemble results in separate, rectangular tables.
import pandas as pd
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
pd.DataFrame(results).to_csv(REPORTS_DIR / "ensemble_validation_results.csv", index=False)
