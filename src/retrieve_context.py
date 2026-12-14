"""Lazy prototype retrieval; validation uses a separate, verified index."""
import json
from functools import lru_cache

from embeddings import get_embedding_model
from pipeline_utils import (
    index_paths, load_label_names, validate_query, validate_top_k, verify_index_files,
)


@lru_cache(maxsize=2)
def _load_index(scope):
    import numpy as np
    paths = index_paths(scope)
    if scope == "validation":
        if not paths["metadata"].exists():
            raise ValueError("Build the validation prototypes and documents first.")
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if metadata.get("scope") != "validation":
            raise ValueError("Expected a validation index.")
        verify_index_files(paths, metadata, require_documents=True)
    prototypes = np.load(paths["prototypes"], allow_pickle=False)
    documents = json.loads(paths["documents"].read_text(encoding="utf-8"))
    labels = load_label_names()
    if (prototypes.ndim != 2 or prototypes.shape[1] != 384
            or len(documents) != len(prototypes)
            or not np.isfinite(prototypes).all()):
        raise ValueError("Prototype/document dimensions or values are invalid.")
    for idx, document in enumerate(documents):
        label_id = document["intent_id"]
        if (document["prototype_id"] != idx or not 0 <= label_id < len(labels)
                or document["intent"] != labels[label_id]):
            raise ValueError("Prototype documents are not aligned with labels.")
    return prototypes, documents


def retrieve_context(query: str, top_k: int = 5, *, scope="train",
                     candidate_intents=None):
    import numpy as np
    validate_query(query)
    validate_top_k(top_k)
    prototypes, documents = _load_index(scope)
    if candidate_intents is not None:
        candidate_intents = list(candidate_intents)
        if (not candidate_intents or len(set(candidate_intents)) != len(candidate_intents)
                or not set(candidate_intents) <= {d["intent"] for d in documents}):
            raise ValueError("Candidates must be unique known BANKING77 intents.")
    query_embedding = get_embedding_model().encode(
        [query], normalize_embeddings=True,
    )[0]
    scores = prototypes @ query_embedding
    best = {}
    for idx in np.argsort(-scores, kind="stable"):
        document = documents[int(idx)]
        intent = document["intent"]
        if intent not in best:
            best[intent] = {
                "score": float(scores[idx]), "intent": intent,
                "prototype_id": int(idx), "text": document["text"],
            }
    if candidate_intents is None:
        selected = list(best)[:top_k]
    else:
        selected = candidate_intents[:top_k]
    return [
        {"rank": rank, **best[intent]}
        for rank, intent in enumerate(selected, start=1)
    ]


if __name__ == "__main__":
    query = "Why is my card payment being declined?"
    print("Query:", query)
    for result in retrieve_context(query):
        print(result)
