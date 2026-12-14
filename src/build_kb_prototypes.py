"""Build the legacy full-train index or a separate, leakage-free validation index."""
import argparse
import json

from pipeline_utils import (
    ROOT, MINILM_MODEL_NAME, SPLIT_SEED, VALIDATION_SIZE,
    dataset_fingerprint, file_sha256, index_paths, validation_split_indices,
    write_json,
    load_banking77,
)

PROTOTYPES_PER_INTENT = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    args = parser.parse_args()

    import numpy as np
    from sklearn.cluster import KMeans

    train = load_banking77("train")
    texts, labels = list(train["text"]), np.asarray(train["label"])
    labels_names = train.features["label"].names
    embedding_path = ROOT / "data" / "banking77_train_minilm.npy"
    embeddings = np.load(embedding_path, allow_pickle=False)
    if embeddings.shape != (len(labels), 384) or not np.isfinite(embeddings).all():
        raise ValueError("Unexpected MiniLM embedding dimensions or invalid values.")
    if args.split == "validation":
        fit_indices, _ = validation_split_indices(labels)
    else:
        fit_indices = list(range(len(labels)))
    paths = index_paths(args.split)
    prototypes, prototype_labels = [], []
    fit_indices = np.asarray(fit_indices)
    for label_id in range(len(labels_names)):
        if label_id % 10 == 0 or label_id == len(labels_names) - 1:
            print(f"Building prototypes: intent {label_id + 1}/{len(labels_names)}", flush=True)
        selected = fit_indices[labels[fit_indices] == label_id]
        if len(selected) < PROTOTYPES_PER_INTENT:
            raise ValueError(f"Not enough training examples for label {label_id}.")
        kmeans = KMeans(
            n_clusters=PROTOTYPES_PER_INTENT, random_state=SPLIT_SEED, n_init=10,
        ).fit(embeddings[selected])
        centers = kmeans.cluster_centers_
        norms = np.linalg.norm(centers, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero-length prototype.")
        prototypes.extend(centers / norms)
        prototype_labels.extend([label_id] * PROTOTYPES_PER_INTENT)
    np.save(paths["prototypes"], np.asarray(prototypes))
    np.save(paths["labels"], np.asarray(prototype_labels, dtype=np.int64))
    write_json(paths["metadata"], {
        "schema_version": 1, "scope": args.split,
        "split_seed": SPLIT_SEED, "validation_size": VALIDATION_SIZE,
        "fit_indices": fit_indices.tolist(),
        "dataset_fingerprint": dataset_fingerprint(texts, labels),
        "embedding_model": MINILM_MODEL_NAME,
        "training_embeddings_sha256": file_sha256(embedding_path),
        "prototypes_sha256": file_sha256(paths["prototypes"]),
        "labels_sha256": file_sha256(paths["labels"]),
        "prototypes_per_intent": PROTOTYPES_PER_INTENT,
    })
    print("Saved index:", paths["prototypes"])
    print("Scope:", args.split, "training examples:", len(fit_indices))


if __name__ == "__main__":
    main()
