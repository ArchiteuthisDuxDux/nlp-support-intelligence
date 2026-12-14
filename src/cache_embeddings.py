from pathlib import Path

import numpy as np
from datasets import load_dataset

from embeddings import build_embeddings


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

dataset = load_dataset("PolyAI/banking77")

train_texts = dataset["train"]["text"]
test_texts = dataset["test"]["text"]


print("Building train embeddings...")
train_embeddings = build_embeddings(train_texts)

print("Building test embeddings...")
test_embeddings = build_embeddings(test_texts)


np.save(
    DATA_DIR / "banking77_train_minilm.npy",
    train_embeddings,
)

np.save(
    DATA_DIR / "banking77_test_minilm.npy",
    test_embeddings,
)


print("Saved:")
print(DATA_DIR / "banking77_train_minilm.npy")
print(DATA_DIR / "banking77_test_minilm.npy")

print("Train shape:", train_embeddings.shape)
print("Test shape:", test_embeddings.shape)