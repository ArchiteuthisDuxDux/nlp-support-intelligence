from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"

from pipeline_utils import load_label_names

dataset = load_dataset("PolyAI/banking77")
if dataset["train"].features["label"].names != load_label_names():
    raise ValueError("Dataset label order differs from the saved model contract.")

texts = dataset["train"]["text"]
labels = list(dataset["train"]["label"])

train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_tokens = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)

val_tokens = tokenizer(
    val_texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False,
)

print("Train samples:", len(train_texts))
print("Validation samples:", len(val_texts))

print("Train input_ids shape:")
print(len(train_tokens["input_ids"]), len(train_tokens["input_ids"][0]))

print("Validation input_ids shape:")
print(len(val_tokens["input_ids"]), len(val_tokens["input_ids"][0]))

print("\nExample:")
print(train_texts[0])
print(train_tokens["input_ids"][0][:20])


from transformer_dataset import Banking77Dataset

train_dataset = Banking77Dataset(
    train_tokens,
    train_labels,
)

val_dataset = Banking77Dataset(
    val_tokens,
    val_labels,
)

print("\nDataset lengths:")
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))

sample = train_dataset[0]

print("\nSample keys:")
print(sample.keys())

print("input_ids shape:", sample["input_ids"].shape)
print("attention_mask shape:", sample["attention_mask"].shape)
print("label:", sample["labels"])