from pathlib import Path

import numpy as np

from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

PROTOTYPES_PATH = (
    ROOT / "data" / "knowledge_base_prototypes.npy"
)

PROTOTYPE_LABELS_PATH = (
    ROOT / "data" / "knowledge_base_prototype_labels.npy"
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

label_names = (
    dataset["train"]
    .features["label"]
    .names
)

prototypes = np.load(
    PROTOTYPES_PATH
)

prototype_labels = np.load(
    PROTOTYPE_LABELS_PATH
)

test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)


print("Prototypes:", prototypes.shape)
print("Prototype labels:", prototype_labels.shape)
print("Test embeddings:", test_embeddings.shape)


# =========================
# Query -> prototype similarity
# =========================

prototype_similarities = cosine_similarity(
    test_embeddings,
    prototypes,
)

print(
    "Prototype similarity matrix:",
    prototype_similarities.shape,
)


# =========================
# Aggregate prototypes -> intents
# =========================

num_intents = len(label_names)

intent_similarities = np.zeros(
    (
        len(test_embeddings),
        num_intents,
    ),
    dtype=np.float32,
)


for label_id in range(num_intents):

    mask = prototype_labels == label_id

    # Best matching prototype of this intent
    intent_similarities[:, label_id] = (
        prototype_similarities[:, mask]
        .max(axis=1)
    )


print(
    "Intent similarity matrix:",
    intent_similarities.shape,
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


for i in range(len(test_labels)):

    ranked_labels = np.argsort(
        intent_similarities[i]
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

print("\nPrototype retrieval results")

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