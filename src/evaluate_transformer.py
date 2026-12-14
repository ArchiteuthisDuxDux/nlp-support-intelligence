from pathlib import Path

import numpy as np
import torch
import pandas as pd

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from transformer_dataset import Banking77Dataset


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "distilbert_banking77"

BATCH_SIZE = 32

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Load dataset
dataset = load_dataset("PolyAI/banking77")

texts = dataset["train"]["text"]
labels = list(dataset["train"]["label"])

label_names = dataset["train"].features["label"].names


# Same split as training
_, val_texts, _, val_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)


# Load tokenizer/model
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)
model.eval()


# Tokenize validation
val_tokens = tokenizer(
    val_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)

val_dataset = Banking77Dataset(
    val_tokens,
    val_labels,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# Predict
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in val_loader:

        labels_batch = batch["labels"].numpy()

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        preds = torch.argmax(
            outputs.logits,
            dim=1,
        )

        all_preds.extend(
            preds.cpu().numpy()
        )

        all_labels.extend(
            labels_batch
        )


# Classification report
report = classification_report(
    all_labels,
    all_preds,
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


print("\nWorst 15 classes:")
print(
    class_report[
        ["precision", "recall", "f1-score", "support"]
    ].head(15)
)

worst_classes = class_report.head(10).index.tolist()

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

for class_name in worst_classes:
    class_id = label_names.index(class_name)

    mask = all_labels == class_id

    true_subset = all_labels[mask]
    pred_subset = all_preds[mask]

    wrong_preds = pred_subset[pred_subset != class_id]

    print(f"\n{class_name}")

    if len(wrong_preds) == 0:
        print("  No errors")
        continue

    values, counts = np.unique(
        wrong_preds,
        return_counts=True,
    )

    order = np.argsort(counts)[::-1]

    for idx in order[:5]:
        pred_id = values[idx]
        count = counts[idx]

        print(
            f"  -> {label_names[pred_id]}: {count}"
        )