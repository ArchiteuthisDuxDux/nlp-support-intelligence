"""Lazy, shared MiniLM encoder. Importing this module does not load a model."""
from functools import lru_cache

from pipeline_utils import MINILM_MODEL_NAME
from runtime_config import load_settings


@lru_cache(maxsize=1)
def get_embedding_model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(
        MINILM_MODEL_NAME, device=device,
        local_files_only=load_settings()["offline_only"],
    )


def build_embeddings(texts):
    return get_embedding_model().encode(
        texts, batch_size=64, show_progress_bar=True,
        normalize_embeddings=True,
    )


if __name__ == "__main__":
    embeddings = build_embeddings([
        "Why was my card declined?",
        "I transferred money yesterday",
        "Where is my cash?",
    ])
    print("shape:", embeddings.shape)
    print(embeddings[:2])
