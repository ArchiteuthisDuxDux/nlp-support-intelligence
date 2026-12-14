from pathlib import Path

import numpy as np
import pandas as pd

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

EMBEDDINGS_PATH = DATA_DIR / "banking77_train_minilm.npy"
VAL_RESULTS_PATH = REPORTS_DIR / "validation_results.csv"


dataset = load_dataset("PolyAI/banking77")

y = list(dataset["train"]["label"])


X_embeddings = np.load(EMBEDDINGS_PATH)

print("Loaded embeddings:", X_embeddings.shape)


X_train, X_val, y_train, y_val = train_test_split(
    X_embeddings,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)


configs = [
    {
        "iterations": 300,
        "depth": 6,
        "learning_rate": 0.05,
    },
    {
        "iterations": 500,
        "depth": 6,
        "learning_rate": 0.03,
    },
    {
        "iterations": 300,
        "depth": 7,
        "learning_rate": 0.05,
    },
    {
        "iterations": 500,
        "depth": 7,
        "learning_rate": 0.03,
    },
]


results_list = []

for i, config in enumerate(configs, start=1):

    print("\n" + "=" * 60)
    print(f"Experiment {i}/{len(configs)}")
    print("Config:", config)
    print("=" * 60)

    model = CatBoostClassifier(
        iterations=config["iterations"],
        depth=config["depth"],
        learning_rate=config["learning_rate"],
        loss_function="MultiClass",
        task_type="GPU",
        devices="0",
        verbose=False,
        random_seed=42,
    )

    model.fit(
        X_train,
        y_train,
    )

    y_pred = model.predict(X_val).reshape(-1).astype(int)

    accuracy = accuracy_score(
        y_val,
        y_pred,
    )

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro",
    )

    weighted_f1 = f1_score(
        y_val,
        y_pred,
        average="weighted",
    )

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    results_list.append(
        {
            "model": "MiniLM embeddings + CatBoost",
            "iterations": config["iterations"],
            "depth": config["depth"],
            "learning_rate": config["learning_rate"],
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
    )


results = pd.DataFrame(results_list)

results = results.sort_values(
    "macro_f1",
    ascending=False,
).reset_index(drop=True)


print("\n" + "=" * 60)
print("Validation results")
print("=" * 60)

print(results)


results.to_csv(
    VAL_RESULTS_PATH,
    index=False,
)

print("\nSaved to:")
print(VAL_RESULTS_PATH)


best = results.iloc[0]

print("\nBest configuration:")
print(f"Iterations:    {int(best['iterations'])}")
print(f"Depth:         {int(best['depth'])}")
print(f"Learning rate: {best['learning_rate']}")
print(f"Accuracy:      {best['accuracy']:.4f}")
print(f"Macro F1:      {best['macro_f1']:.4f}")


best_model = CatBoostClassifier(
    iterations=int(best["iterations"]),
    depth=int(best["depth"]),
    learning_rate=float(best["learning_rate"]),
    loss_function="MultiClass",
    task_type="GPU",
    devices="0",
    verbose=False,
    random_seed=42,
)

best_model.fit(
    X_train,
    y_train,
)

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "catboost_minilm_best.cbm"

best_model.save_model(MODEL_PATH)

print("\nSaved best model to:")
print(MODEL_PATH)