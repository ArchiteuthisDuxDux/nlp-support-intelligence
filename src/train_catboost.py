from pathlib import Path

from datasets import load_dataset
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score 

from features import build_text_features
from embeddings import build_embeddings


dataset = load_dataset("PolyAI/banking77")

X_train_text = dataset["train"]["text"]
y_train = list(dataset["train"]["label"])


X_test_text = dataset["test"]["text"]
y_test = list(dataset["test"]["label"])

#X_train = build_text_features(X_train_text)
#X_test = build_text_features(X_test_text)

X_train = build_embeddings(X_train_text)
X_test = build_embeddings(X_test_text)

model = CatBoostClassifier(
    iterations = 500,
    depth = 6,
    learning_rate = 0.05,
    loss_function = "MultiClass",
    task_type = "GPU",
    devices = "0",
    verbose = 100,
    random_seed = 42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test).reshape(-1).astype(int)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average = "macro")
weighted_f1 = f1_score(y_test, y_pred, average = "weighted")

print(f"accuracy: {accuracy:.4f}")
print(f"macro f1: {macro_f1:.4f}")
print(f"weighted f1: {weighted_f1:.4f}")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "baseline_results.csv"

results = pd.read_csv(RESULTS_PATH)

new_row = pd.DataFrame([
    {
        "model": "MiniLM embeddings + CatBoost",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }
])

results = pd.concat([results, new_row], ignore_index=True)

results.to_csv(
    RESULTS_PATH,
    index=False
)

print(results)