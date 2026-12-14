from pathlib import Path

import numpy as np
from datasets import load_dataset
from catboost import CatBoostClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(exist_ok=True)

EMBEDDINGS_PATH = DATA_DIR / "banking77_train_minilm.npy"
MODEL_PATH = MODELS_DIR / "catboost_minilm_final.cbm"


# =========================
# Load data
# =========================

dataset = load_dataset("PolyAI/banking77")

X_train = np.load(EMBEDDINGS_PATH)
y_train = list(dataset["train"]["label"])

print("Train embeddings:", X_train.shape)
print("Train labels:", len(y_train))


# =========================
# Final CatBoost
# =========================

model = CatBoostClassifier(
    iterations=500,
    depth=7,
    learning_rate=0.03,
    loss_function="MultiClass",
    task_type="GPU",
    devices="0",
    verbose=50,
    random_seed=42,
)


model.fit(
    X_train,
    y_train,
)


# =========================
# Save
# =========================

model.save_model(MODEL_PATH)

print("\nSaved final CatBoost model:")
print(MODEL_PATH)