from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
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
    ROOT / "reports" / "model_comparison.csv"
)


# =========================
# Dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

texts = dataset["train"]["text"]
labels = list(dataset["train"]["label"])

label_names = dataset["train"].features["label"].names


# =========================
# Same validation split
# =========================

indices = np.arange(len(labels))

_, val_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

val_labels = np.array(labels)[val_indices]
val_texts = [texts[i] for i in val_indices]


# =========================
# CatBoost
# =========================

X_embeddings = np.load(EMBEDDINGS_PATH)

X_val = X_embeddings[val_indices]

catboost = CatBoostClassifier()
catboost.load_model(CATBOOST_MODEL_PATH)

cat_preds = (
    catboost.predict(X_val)
    .reshape(-1)
    .astype(int)
)

cat_report = classification_report(
    val_labels,
    cat_preds,
    target_names=label_names,
    output_dict=True,
    zero_division=0,
)


# =========================
# Transformer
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


transformer_preds = []

with torch.no_grad():

    for batch in val_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = transformer(**batch)

        preds = torch.argmax(
            outputs.logits,
            dim=1,
        )

        transformer_preds.extend(
            preds.cpu().numpy()
        )


transformer_report = classification_report(
    val_labels,
    transformer_preds,
    target_names=label_names,
    output_dict=True,
    zero_division=0,
)


# =========================
# Compare per class
# =========================

rows = []

for label in label_names:

    cat_f1 = cat_report[label]["f1-score"]
    transformer_f1 = transformer_report[label]["f1-score"]

    rows.append({
        "label": label,
        "catboost_f1": cat_f1,
        "transformer_f1": transformer_f1,
        "delta_transformer_minus_catboost":
            transformer_f1 - cat_f1,
        "support": transformer_report[label]["support"],
    })


comparison = pd.DataFrame(rows)

comparison = comparison.sort_values(
    "delta_transformer_minus_catboost",
    ascending=False,
)

comparison.to_csv(
    REPORT_PATH,
    index=False,
)


print("\nTransformer biggest wins:")
print(
    comparison[
        [
            "label",
            "catboost_f1",
            "transformer_f1",
            "delta_transformer_minus_catboost",
        ]
    ].head(10)
)


print("\nCatBoost biggest wins:")
print(
    comparison[
        [
            "label",
            "catboost_f1",
            "transformer_f1",
            "delta_transformer_minus_catboost",
        ]
    ].tail(10)
)