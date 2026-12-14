from pathlib import Path

import numpy as np
import torch
import pandas as pd

from datasets import load_dataset
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from transformer_dataset import Banking77Dataset


ROOT = Path(__file__).resolve().parents[1]

CATBOOST_MODEL_PATH = ROOT / "models" / "catboost_minilm_final.cbm"
TRANSFORMER_MODEL_PATH = ROOT / "models" / "distilbert_banking77_final"
TEST_EMBEDDINGS_PATH = ROOT / "data" / "banking77_test_minilm.npy"

REPORT_PATH = ROOT / "reports" / "confidence_analysis.csv"


# =========================
# Load test data
# =========================

dataset = load_dataset("PolyAI/banking77")

test_texts = list(dataset["test"]["text"])
test_labels = np.array(dataset["test"]["label"])


# =========================
# CatBoost probabilities
# =========================

X_test = np.load(TEST_EMBEDDINGS_PATH)

catboost = CatBoostClassifier()
catboost.load_model(CATBOOST_MODEL_PATH)

cat_probs = catboost.predict_proba(X_test)


# =========================
# Transformer probabilities
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(
    TRANSFORMER_MODEL_PATH
)

transformer = AutoModelForSequenceClassification.from_pretrained(
    TRANSFORMER_MODEL_PATH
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
    0.8 * cat_probs
    + 0.2 * transformer_probs
)

predictions = np.argmax(
    ensemble_probs,
    axis=1,
)

confidence = np.max(
    ensemble_probs,
    axis=1,
)

correct = predictions == test_labels


# =========================
# Analysis table
# =========================

df = pd.DataFrame({
    "text": test_texts,
    "true_label": test_labels,
    "predicted_label": predictions,
    "confidence": confidence,
    "correct": correct,
})


print("Mean confidence overall:")
print(df["confidence"].mean())

print("\nMean confidence when correct:")
print(
    df.loc[df["correct"], "confidence"].mean()
)

print("\nMean confidence when wrong:")
print(
    df.loc[~df["correct"], "confidence"].mean()
)


print("\nConfidence quantiles:")
print(
    df["confidence"].quantile(
        [0.1, 0.25, 0.5, 0.75, 0.9]
    )
)


df.to_csv(
    REPORT_PATH,
    index=False,
)

print("\nSaved to:")
print(REPORT_PATH)