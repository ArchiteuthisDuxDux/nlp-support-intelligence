from pathlib import Path

import numpy as np
import torch
import pandas as pd

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

RESULTS_PATH = (
    ROOT / "reports" / "final_test_results.csv"
)


# =========================
# Load untouched test set
# =========================

dataset = load_dataset("PolyAI/banking77")

test_texts = list(dataset["test"]["text"])
test_labels = np.array(dataset["test"]["label"])

print("Test samples:", len(test_texts))


# =========================
# CatBoost
# =========================

X_test = np.load(TEST_EMBEDDINGS_PATH)

print("Test embeddings:", X_test.shape)

catboost = CatBoostClassifier()
catboost.load_model(CATBOOST_MODEL_PATH)

cat_probs = catboost.predict_proba(X_test)

cat_preds = np.argmax(
    cat_probs,
    axis=1,
)

cat_accuracy = accuracy_score(
    test_labels,
    cat_preds,
)

cat_macro_f1 = f1_score(
    test_labels,
    cat_preds,
    average="macro",
)

cat_weighted_f1 = f1_score(
    test_labels,
    cat_preds,
    average="weighted",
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

transformer_preds = np.argmax(
    transformer_probs,
    axis=1,
)


transformer_accuracy = accuracy_score(
    test_labels,
    transformer_preds,
)

transformer_macro_f1 = f1_score(
    test_labels,
    transformer_preds,
    average="macro",
)

transformer_weighted_f1 = f1_score(
    test_labels,
    transformer_preds,
    average="weighted",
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

ensemble_preds = np.argmax(
    ensemble_probs,
    axis=1,
)


ensemble_accuracy = accuracy_score(
    test_labels,
    ensemble_preds,
)

ensemble_macro_f1 = f1_score(
    test_labels,
    ensemble_preds,
    average="macro",
)

ensemble_weighted_f1 = f1_score(
    test_labels,
    ensemble_preds,
    average="weighted",
)


# =========================
# Results
# =========================

results = pd.DataFrame([
    {
        "model": "MiniLM + CatBoost",
        "accuracy": cat_accuracy,
        "macro_f1": cat_macro_f1,
        "weighted_f1": cat_weighted_f1,
    },
    {
        "model": "DistilBERT",
        "accuracy": transformer_accuracy,
        "macro_f1": transformer_macro_f1,
        "weighted_f1": transformer_weighted_f1,
    },
    {
        "model": "Ensemble 0.8 CatBoost + 0.2 DistilBERT",
        "accuracy": ensemble_accuracy,
        "macro_f1": ensemble_macro_f1,
        "weighted_f1": ensemble_weighted_f1,
    },
])

results = results.sort_values(
    "macro_f1",
    ascending=False,
)

print("\nFinal untouched test results:")
print(results.to_string(index=False))


results.to_csv(
    RESULTS_PATH,
    index=False,
)

print("\nSaved to:")
print(RESULTS_PATH)