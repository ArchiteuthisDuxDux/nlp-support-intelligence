from pathlib import Path
import json
from pipeline_utils import SPLIT_SEED, dataset_fingerprint, load_label_names, write_json

import torch

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    set_seed,
    AutoModelForSequenceClassification,
)
from torch.optim import AdamW

from transformer_dataset import Banking77Dataset


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "distilbert-base-uncased"

MODEL_DIR = ROOT / "models" / "distilbert_banking77_final"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


set_seed(SPLIT_SEED)
NUM_LABELS = 77
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 2e-5


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# =========================
# Load full train dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

train_texts = list(dataset["train"]["text"])
train_labels = list(dataset["train"]["label"])
if dataset["train"].features["label"].names != load_label_names():
    raise ValueError("Dataset label order differs from the saved model contract.")

print("Train samples:", len(train_texts))
names = load_label_names()
selection_path = ROOT / "models" / "distilbert_banking77" / "training_metadata.json"
if selection_path.exists():
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (selection["model_name"] != MODEL_NAME
            or selection["dataset_fingerprint"] != dataset_fingerprint(train_texts, train_labels)
            or selection["learning_rate"] != LEARNING_RATE
            or selection["batch_size"] != BATCH_SIZE
            or not 1 <= selection["best_epoch"] <= selection["max_epochs"]):
        raise ValueError("Validation training metadata does not match the final training recipe.")
    EPOCHS = selection["best_epoch"]
else:
    print("No selected best epoch metadata; using the legacy 5 epochs.")



# =========================
# Tokenizer
# =========================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

train_tokens = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)


train_dataset = Banking77Dataset(
    train_tokens,
    train_labels,
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)


# =========================
# Model
# =========================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=dict(enumerate(names)),
    label2id={name: idx for idx, name in enumerate(names)},
)

model.to(device)


optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
)


# =========================
# Train on ALL training data
# =========================

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    model.train()

    total_loss = 0.0

    for step, batch in enumerate(
        train_loader,
        start=1,
    ):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if step % 50 == 0:

            avg_loss = total_loss / step

            print(
                f"Step {step}/{len(train_loader)} "
                f"- loss: {avg_loss:.4f}"
            )


# =========================
# Save final model
# =========================

model.save_pretrained(
    MODEL_DIR
)

tokenizer.save_pretrained(
    MODEL_DIR
)


print("\nSaved final Transformer model:")
print(MODEL_DIR)
write_json(MODEL_DIR / "training_metadata.json", {
    "model_name": MODEL_NAME, "seed": SPLIT_SEED, "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
    "dataset_fingerprint": dataset_fingerprint(train_texts, train_labels),
    "split": "full_train",
})
