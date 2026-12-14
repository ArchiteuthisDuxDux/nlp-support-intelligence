from pathlib import Path

import json
import numpy as np

from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data" / "knowledge_base.json"
)

KB_EMBEDDINGS_PATH = (
    ROOT / "data" / "knowledge_base_minilm.npy"
)

TEST_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_test_minilm.npy"
)


# =========================
# Load knowledge base
# =========================

with open(
    KB_PATH,
    "r",
    encoding="utf-8",
) as f:
    knowledge_base = json.load(f)


kb_embeddings = np.load(
    KB_EMBEDDINGS_PATH
)

print(
    "Knowledge base embeddings:",
    kb_embeddings.shape,
)


# =========================
# Load BANKING77 test
# =========================

dataset = load_dataset("PolyAI/banking77")

test_labels = np.array(
    dataset["test"]["label"]
)

test_texts = list(
    dataset["test"]["text"]
)

test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)

print(
    "Test embeddings:",
    test_embeddings.shape,
)


# =========================
# Similarity
# =========================

similarities = cosine_similarity(
    test_embeddings,
    kb_embeddings,
)

print(
    "Similarity matrix:",
    similarities.shape,
)


# =========================
# Metrics
# =========================

ks = [1, 3, 5]

hits = {
    k: 0
    for k in ks
}

reciprocal_ranks = []


for i in range(len(test_labels)):

    scores = similarities[i]

    ranked_indices = np.argsort(
        scores
    )[::-1]

    # KB document id is the BANKING77 label id
    ranked_labels = np.array([
        knowledge_base[idx]["id"]
        for idx in ranked_indices
    ])

    true_label = test_labels[i]


    for k in ks:
        if true_label in ranked_labels[:k]:
            hits[k] += 1


    correct_position = np.where(
        ranked_labels == true_label
    )[0]

    if len(correct_position) > 0:

        rank = correct_position[0] + 1

        reciprocal_ranks.append(
            1.0 / rank
        )

    else:
        reciprocal_ranks.append(0.0)


# =========================
# Results
# =========================

print("\nKB retrieval results")

for k in ks:

    recall = (
        hits[k]
        / len(test_labels)
    )

    print(
        f"Recall@{k}: {recall:.4f}"
    )


mrr = np.mean(
    reciprocal_ranks
)

print(
    f"MRR:      {mrr:.4f}"
)