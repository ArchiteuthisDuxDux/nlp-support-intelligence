"""Build prompt examples from exactly the partition used for the prototypes."""
import argparse
import json

from pipeline_utils import (
    ROOT, dataset_fingerprint, file_sha256, index_paths,
    validate_index_metadata, validation_split_indices, verify_index_files,
    write_json,
    load_banking77,
)

EXAMPLES_PER_PROTOTYPE = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    import numpy as np

    train = load_banking77("train")
    texts, labels = list(train["text"]), np.asarray(train["label"])
    names = train.features["label"].names
    paths = index_paths(args.split)
    if not paths["metadata"].exists():
        raise ValueError("Rebuild prototypes with build_kb_prototypes.py first.")
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if args.split == "validation":
        fit, heldout = validation_split_indices(labels)
        validate_index_metadata(
            metadata, dataset_fingerprint(texts, labels), fit, heldout,
        )
    else:
        fit = list(range(len(labels)))
        if (metadata.get("scope") != "train"
                or metadata.get("dataset_fingerprint") != dataset_fingerprint(texts, labels)
                or metadata.get("fit_indices") != fit):
            raise ValueError("Full-train prototype provenance does not match.")
    verify_index_files(paths, metadata)
    embedding_path = ROOT / "data" / "banking77_train_minilm.npy"
    if file_sha256(embedding_path) != metadata["training_embeddings_sha256"]:
        raise ValueError("Training embeddings changed after prototype generation.")
    embeddings = np.load(embedding_path, allow_pickle=False)
    prototypes = np.load(paths["prototypes"], allow_pickle=False)
    prototype_labels = np.load(paths["labels"], allow_pickle=False)
    if embeddings.shape != (len(labels), prototypes.shape[1]):
        raise ValueError("Embedding rows do not match the dataset.")
    fit = np.asarray(fit)
    documents = []
    for prototype_id, (prototype, label_id) in enumerate(zip(prototypes, prototype_labels)):
        label_id = int(label_id)
        indices = fit[labels[fit] == label_id]
        vectors = embeddings[indices]
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Zero-length training embedding.")
        scores = vectors @ prototype / norms
        nearest = indices[np.argsort(-scores, kind="stable")[:EXAMPLES_PER_PROTOTYPE]]
        examples = [texts[int(idx)] for idx in nearest]
        intent = names[label_id]
        documents.append({
            "prototype_id": prototype_id, "intent_id": label_id, "intent": intent,
            "source_indices": nearest.tolist(), "examples": examples,
            "text": f"Intent: {intent.replace('_', ' ')}\n\n"
                    "Representative user requests:\n"
                    + "\n".join(f"- {example}" for example in examples),
        })
    write_json(paths["documents"], documents)
    metadata["documents_sha256"] = file_sha256(paths["documents"])
    write_json(paths["metadata"], metadata)
    print("Saved:", paths["documents"], "documents:", len(documents))


if __name__ == "__main__":
    main()
