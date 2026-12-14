from pathlib import Path

import numpy as np
from datasets import load_dataset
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

train_labels = np.array(
    dataset["train"]["label"]
)

test_labels = np.array(
    dataset["test"]["label"]
)


# =========================
# Load embeddings
# =========================

train_embeddings = np.load(
    TRAIN_EMBEDDINGS_PATH
)

test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)

print("Train:", train_embeddings.shape)
print("Test:", test_embeddings.shape)


# =========================
# Cosine similarity
# =========================

similarities = cosine_similarity(
    test_embeddings,
    train_embeddings,
)

print("Similarity matrix:", similarities.shape)


# =========================
# Retrieval metrics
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

    ranked_labels = train_labels[
        ranked_indices
    ]

    true_label = test_labels[i]


    # Recall@K / Hit@K
    for k in ks:

        if true_label in ranked_labels[:k]:
            hits[k] += 1


    # Reciprocal rank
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
# Print results
# =========================

print("\nRetrieval results")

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