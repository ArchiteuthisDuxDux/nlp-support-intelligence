import re
from pathlib import Path

import numpy as np

from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

TRAIN_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_train_minilm.npy"
)

TEST_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_test_minilm.npy"
)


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
# Tokenizer for BM25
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
# BM25
# =========================

bm25 = BM25Okapi(
    tokenized_train
)


# =========================
# Dense embeddings
# =========================

train_embeddings = np.load(
    TRAIN_EMBEDDINGS_PATH
)

test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)

dense_similarities = cosine_similarity(
    test_embeddings,
    train_embeddings,
)


# =========================
# RRF parameters
# =========================

RRF_K = 60

TOP_CANDIDATES = 100


ks = [1, 3, 5]

hits = {
    k: 0
    for k in ks
}

reciprocal_ranks = []


# =========================
# Retrieval loop
# =========================

for i in range(len(test_texts)):

    # -------------------------
    # Dense ranking
    # -------------------------

    dense_scores = dense_similarities[i]

    dense_indices = np.argsort(
        dense_scores
    )[::-1][:TOP_CANDIDATES]


    # -------------------------
    # BM25 ranking
    # -------------------------

    bm25_scores = bm25.get_scores(
        tokenized_test[i]
    )

    bm25_indices = np.argsort(
        bm25_scores
    )[::-1][:TOP_CANDIDATES]


    # -------------------------
    # Reciprocal Rank Fusion
    # -------------------------

    fused_scores = {}


    for rank, idx in enumerate(
        dense_indices,
        start=1,
    ):

        fused_scores[idx] = (
            fused_scores.get(idx, 0.0)
            + 1.0 / (RRF_K + rank)
        )


    for rank, idx in enumerate(
        bm25_indices,
        start=1,
    ):

        fused_scores[idx] = (
            fused_scores.get(idx, 0.0)
            + 1.0 / (RRF_K + rank)
        )


    ranked_indices = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )


    ranked_labels = train_labels[
        ranked_indices
    ]

    true_label = test_labels[i]


    # -------------------------
    # Recall@K
    # -------------------------

    for k in ks:

        if true_label in ranked_labels[:k]:
            hits[k] += 1


    # -------------------------
    # MRR
    # -------------------------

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

print("\nHybrid RRF retrieval results")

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