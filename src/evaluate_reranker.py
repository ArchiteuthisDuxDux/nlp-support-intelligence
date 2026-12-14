import re
from pathlib import Path

import numpy as np

from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

TRAIN_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_train_minilm.npy"
)

TEST_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_test_minilm.npy"
)


RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
TOP_RETRIEVAL = 10

dataset = load_dataset("PolyAI/banking77")

train_texts = list(dataset["train"]["text"])
test_texts = list(dataset["test"]["text"])

train_labels = np.array(
    dataset["train"]["label"]
)

test_labels = np.array(
    dataset["test"]["label"]
)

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

bm25 = BM25Okapi(
    tokenized_train
)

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

reranker = CrossEncoder(
    RERANKER_NAME
)

top1_hits = 0
top3_hits = 0
top5_hits = 0

reciprocal_ranks = []

for i, query in enumerate(test_texts):
    dense_scores = dense_similarities[i]

    dense_indices = np.argsort(
        dense_scores
    )[::-1][:100]

    bm25_scores = bm25.get_scores(
        tokenized_test[i]
    )

    bm25_indices = np.argsort(
        bm25_scores
    )[::-1][:100]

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


    candidate_indices = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )[:TOP_RETRIEVAL]

    pairs = [
        [
            query,
            train_texts[idx],
        ]
        for idx in candidate_indices
    ]

    reranker_scores = reranker.predict(
        pairs
    )

    reranked_order = np.argsort(
        reranker_scores
    )[::-1]

    reranked_indices = [
        candidate_indices[j]
        for j in reranked_order
    ]

    ranked_labels = train_labels[
        reranked_indices
    ]

    true_label = test_labels[i]

    if true_label in ranked_labels[:1]:
        top1_hits += 1

    if true_label in ranked_labels[:3]:
        top3_hits += 1

    if true_label in ranked_labels[:5]:
        top5_hits += 1


    correct_positions = np.where(
        ranked_labels == true_label
    )[0]

    if len(correct_positions) > 0:
        first_rank = correct_positions[0] + 1
        reciprocal_ranks.append(
            1.0 / first_rank
        )
    else:
        reciprocal_ranks.append(0.0)


    if (i + 1) % 100 == 0:
        print(
            f"Processed {i + 1}/{len(test_texts)}"
        )

n = len(test_texts)

print("\nReranked retrieval results")

print(
    f"Recall@1: {top1_hits / n:.4f}"
)

print(
    f"Recall@3: {top3_hits / n:.4f}"
)

print(
    f"Recall@5: {top5_hits / n:.4f}"
)

print(
    f"MRR:      {np.mean(reciprocal_ranks):.4f}"
)