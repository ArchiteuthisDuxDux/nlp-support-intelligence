from pathlib import Path

import numpy as np
import torch

from datasets import load_dataset
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from transformer_dataset import Banking77Dataset


ROOT = Path(__file__).resolve().parents[1]

CATBOOST_MODEL_PATH = (
    ROOT / "models" / "catboost_minilm_final.cbm"
)

TRANSFORMER_MODEL_PATH = (
    ROOT / "models" / "distilbert_banking77_final"
)

TEST_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_test_minilm.npy"
)


THRESHOLD = 0.60

CATBOOST_WEIGHT = 0.80
TRANSFORMER_WEIGHT = 0.20


# =========================
# Test data
# =========================

dataset = load_dataset("PolyAI/banking77")

test_texts = list(dataset["test"]["text"])

test_labels = np.array(
    dataset["test"]["label"]
)


# =========================
# CatBoost
# =========================

X_test = np.load(
    TEST_EMBEDDINGS_PATH
)

catboost = CatBoostClassifier()

catboost.load_model(
    CATBOOST_MODEL_PATH
)

cat_probs = catboost.predict_proba(
    X_test
)


# =========================
# Transformer
# =========================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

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


test_tokens = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)

test_dataset = Banking77Dataset(
    test_tokens,
    test_labels.tolist(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
)


transformer_probs = []

with torch.no_grad():

    for batch in test_loader:

        batch.pop("labels")

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = transformer(**batch)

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


# =========================
# Ensemble
# =========================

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


# =========================
# Fallback policy
# =========================

accepted = confidence >= THRESHOLD

accepted_count = accepted.sum()
rejected_count = len(test_labels) - accepted_count

coverage = accepted.mean()

accepted_accuracy = (
    predictions[accepted]
    == test_labels[accepted]
).mean()

fallback_rate = 1.0 - coverage


print(f"Threshold:          {THRESHOLD:.2f}")
print(f"Coverage:           {coverage:.4f}")
print(f"Fallback rate:      {fallback_rate:.4f}")
print(f"Accepted accuracy:  {accepted_accuracy:.4f}")
print(f"Accepted requests:  {accepted_count}")
print(f"Fallback requests:  {rejected_count}")