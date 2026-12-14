from pathlib import Path

import numpy as np
import pandas as pd

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


ROOT = Path(__file__).resolve().parents[1]

EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_train_minilm.npy"
)

MODEL_PATH = (
    ROOT / "models" / "catboost_minilm_best.cbm"
)


# =========================
# Load data
# =========================

dataset = load_dataset("PolyAI/banking77")

X_embeddings = np.load(EMBEDDINGS_PATH)
y = list(dataset["train"]["label"])

label_names = dataset["train"].features["label"].names


# =========================
# Same validation split
# =========================

_, X_val, _, y_val = train_test_split(
    X_embeddings,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


# =========================
# Load model
# =========================

model = CatBoostClassifier()

model.load_model(MODEL_PATH)


# =========================
# Prediction
# =========================

y_pred = (
    model.predict(X_val)
    .reshape(-1)
    .astype(int)
)


# =========================
# Classification report
# =========================

report = classification_report(
    y_val,
    y_pred,
    target_names=label_names,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).T

class_report = report_df.iloc[:77].copy()

class_report = class_report.sort_values(
    "f1-score",
    ascending=True,
)


print("\nWorst 15 CatBoost classes:")

print(
    class_report[
        ["precision", "recall", "f1-score", "support"]
    ].head(15)
)

