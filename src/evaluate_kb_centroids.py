from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

CENTROIDS_PATH = (
    ROOT / "data" / "knowledge_base_centroids.npy"
)

TEST_EMBEDDINGS_PATH = (
    ROOT / "data" / "banking77_test_minilm.npy"
)


# =========================
# Load data
# =========================

dataset = load_dataset("PolyAI/banking77")

test_labels = np.array(
    dataset["test"]["label"]
)

centroids = np.load(
    CENTROIDS_PATH
)

test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)

print("Centroids:", centroids.shape)
print("Test embeddings:", test_embeddings.shape)


# =========================
# Similarity
# =========================

similarities = cosine_similarity(
    test_embeddings,
    centroids,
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

    ranked_labels = np.argsort(
        similarities[i]
    )[::-1]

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

print("\nCentroid retrieval results")

for k in ks:
    recall = hits[k] / len(test_labels)

    print(
        f"Recall@{k}: {recall:.4f}"
    )

mrr = np.mean(
    reciprocal_ranks
)

print(
    f"MRR:      {mrr:.4f}"
)