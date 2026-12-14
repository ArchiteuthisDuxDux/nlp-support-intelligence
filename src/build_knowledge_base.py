from pathlib import Path
import json

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

KB_PATH = DATA_DIR / "knowledge_base.json"
KB_EMBEDDINGS_PATH = DATA_DIR / "knowledge_base_minilm.npy"

MODEL_NAME = "all-MiniLM-L6-v2"

EXAMPLES_PER_INTENT = 8


# =========================
# Load BANKING77
# =========================

dataset = load_dataset("PolyAI/banking77")

train = dataset["train"]

texts = list(train["text"])
labels = np.array(train["label"])

label_names = train.features["label"].names


# =========================
# Build one document
# per intent
# =========================

knowledge_base = []


for label_id, intent_name in enumerate(label_names):

    indices = np.where(
        labels == label_id
    )[0]

    intent_texts = [
        texts[i]
        for i in indices
    ]

    # Deterministic selection for now.
    # We simply take several examples from the class.
    examples = intent_texts[
        :EXAMPLES_PER_INTENT
    ]

    readable_title = (
        intent_name
        .replace("_", " ")
        .strip()
    )

    document_text = (
        f"Intent: {readable_title}\n\n"
        "Representative user requests:\n"
        + "\n".join(
            f"- {example}"
            for example in examples
        )
    )

    knowledge_base.append(
        {
            "id": label_id,
            "intent": intent_name,
            "title": readable_title,
            "examples": examples,
            "text": document_text,
        }
    )


# =========================
# Save JSON
# =========================

with open(
    KB_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        knowledge_base,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "Knowledge base documents:",
    len(knowledge_base),
)

print(
    "Saved:",
    KB_PATH,
)


# =========================
# Build embeddings
# =========================

embedding_model = SentenceTransformer(
    MODEL_NAME
)

documents = [
    document["text"]
    for document in knowledge_base
]

embeddings = embedding_model.encode(
    documents,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
)


np.save(
    KB_EMBEDDINGS_PATH,
    embeddings,
)


print(
    "Embeddings shape:",
    embeddings.shape,
)

print(
    "Saved:",
    KB_EMBEDDINGS_PATH,
)


# =========================
# Preview
# =========================

print("\nExample document:\n")
print(
    knowledge_base[0]["text"]
)