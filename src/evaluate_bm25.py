import re

import numpy as np
from datasets import load_dataset
from rank_bm25 import BM25Okapi


# =========================
# Load dataset
# =========================

dataset = load_dataset("PolyAI/banking77")

train_texts = list(dataset["train"]["text"])
test_texts = list(dataset["test"]["text"])

train_labels = np.array(
    dataset["train"]["label"]
)

test_labels = np.array(
    dataset["test"]["label"]
)


# =========================
# Simple tokenizer
# =========================

def tokenize(text):
    return re.findall(
        r"\b\w+\b",
        text.lower(),
    )


tokenized_train = [
    tokenize(text)
    for text in train_texts
]

tokenized_test = [
    tokenize(text)
    for text in test_texts
]


# =========================
# Build BM25 index
# =========================

bm25 = BM25Okapi(
    tokenized_train
)


# =========================
# Retrieval metrics
# =========================

ks = [1, 3, 5]

hits = {
    k: 0
    for k in ks
}

reciprocal_ranks = []


for i, query_tokens in enumerate(tokenized_test):

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = np.argsort(
        scores
    )[::-1]

    ranked_labels = train_labels[
        ranked_indices
    ]

    true_label = test_labels[i]


    for k in ks:

        if true_label in ranked_labels[:k]:
            hits[k] += 1


    correct_positions = np.where(
        ranked_labels == true_label
    )[0]

    if len(correct_positions) > 0:

        first_rank = (
            correct_positions[0] + 1
        )

        reciprocal_ranks.append(
            1.0 / first_rank
        )

    else:
        reciprocal_ranks.append(0.0)


# =========================
# Results
# =========================

print("\nBM25 retrieval results")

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

print(f"MRR:      {mrr:.4f}")