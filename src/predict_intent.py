"""Intent inference with lazy initialization and the original response contract."""
from functools import lru_cache
from pathlib import Path

from embeddings import get_embedding_model
from pipeline_utils import load_label_names, validate_query, validate_top_k

ROOT = Path(__file__).resolve().parents[1]
CATBOOST_MODEL_PATH = ROOT / "models" / "catboost_minilm_final.cbm"
TRANSFORMER_MODEL_PATH = ROOT / "models" / "distilbert_banking77_final"
CATBOOST_WEIGHT = 0.80
TRANSFORMER_WEIGHT = 0.20
CONFIDENCE_THRESHOLD = 0.60


@lru_cache(maxsize=1)
def _load_models():
    import torch
    from catboost import CatBoostClassifier
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    labels = load_label_names()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catboost = CatBoostClassifier()
    catboost.load_model(str(CATBOOST_MODEL_PATH))
    if list(map(int, catboost.classes_)) != list(range(len(labels))):
        raise ValueError("CatBoost classes do not match the stored label order.")
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_PATH)
    transformer = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_MODEL_PATH,
    )
    if transformer.config.num_labels != len(labels):
        raise ValueError("Transformer label count does not match BANKING77.")
    transformer.to(device)
    transformer.eval()
    return catboost, tokenizer, transformer, device


def predict_probabilities(text):
    import numpy as np
    import torch

    validate_query(text)
    catboost, tokenizer, transformer, device = _load_models()
    embedding = get_embedding_model().encode([text], normalize_embeddings=True)
    cat_probs = catboost.predict_proba(embedding)[0]
    tokens = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=128,
        return_token_type_ids=False,
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    with torch.inference_mode():
        transformer_probs = torch.softmax(
            transformer(**tokens).logits, dim=1,
        )[0].cpu().numpy()
    if cat_probs.shape != transformer_probs.shape:
        raise ValueError("Model probability shapes do not match.")
    probabilities = (
        CATBOOST_WEIGHT * cat_probs + TRANSFORMER_WEIGHT * transformer_probs
    )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probabilities.")
    return probabilities


def predict_intent(text: str):
    """Preserve intent/confidence/fallback and the original threshold semantics."""
    validate_query(text)
    probabilities = predict_probabilities(text)
    predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__)
    confidence = float(probabilities[predicted_id])
    return {
        "intent": load_label_names()[predicted_id],
        "confidence": confidence,
        "fallback": confidence < CONFIDENCE_THRESHOLD,
    }


def predict_candidates(text: str, top_k: int = 5):
    """Optional classifier candidates; scores are not calibrated probabilities."""
    validate_query(text)
    validate_top_k(top_k)
    probabilities = predict_probabilities(text)
    labels = load_label_names()
    ranked = sorted(
        range(len(probabilities)), key=lambda idx: (-float(probabilities[idx]), idx),
    )[:top_k]
    return [
        {"intent": labels[idx], "confidence": float(probabilities[idx])}
        for idx in ranked
    ]


if __name__ == "__main__":
    for text in [
        "Why was my card declined?", "Where is my transfer?",
        "I want to change my PIN", "My cat has been sick for three days",
    ]:
        print(text)
        print(predict_intent(text))
