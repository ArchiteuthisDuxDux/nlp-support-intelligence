"""Evaluate the optional resolver on held-out low-confidence examples."""
import argparse
import gc
import json
import os
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path

from pipeline_utils import (
    ROOT, MINILM_MODEL_NAME, SPLIT_SEED, dataset_fingerprint, file_sha256,
    load_label_names, select_sample_indices, validation_split_indices,
    verify_validation_index, write_json,
    load_banking77,
)
from runtime_config import load_settings

THRESHOLD = 0.60
CATBOOST_WEIGHT = 0.80
TRANSFORMER_WEIGHT = 0.20


def main(argv=None):
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=settings["max_llm_samples"],
                        help="0 evaluates every fallback example.")
    parser.add_argument("--seed", type=int, default=settings["sample_seed"])
    parser.add_argument("--candidate-mode", default="retrieval",
                        choices=("retrieval", "ensemble", "ensemble-probabilities"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)
    if args.max_samples < 0:
        parser.error("--max-samples must be non-negative.")

    import numpy as np
    import torch
    from catboost import CatBoostClassifier
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformer_dataset import Banking77Dataset
    from llm_intent_resolver import MODEL_NAME as LLM_NAME, _load_llm, resolve_intent_with_llm

    train = load_banking77("train")
    texts, labels = list(train["text"]), np.asarray(train["label"])
    names = load_label_names()
    if train.features["label"].names != names:
        raise ValueError("Dataset label order changed.")
    fit_indices, val_indices = validation_split_indices(labels)
    # Reject the old full-train index before loading any LLM or classifier.
    index_metadata = verify_validation_index(texts, labels, fit_indices, val_indices)
    cat_path = ROOT / "models" / "catboost_minilm_best.cbm"
    transformer_path = ROOT / "models" / "distilbert_banking77"
    embeddings = np.load(
        ROOT / "data" / "banking77_train_minilm.npy", allow_pickle=False,
    )
    if embeddings.shape != (len(labels), 384):
        raise ValueError("Embedding cache does not match the dataset.")
    catboost = CatBoostClassifier()
    catboost.load_model(str(cat_path))
    if list(map(int, catboost.classes_)) != list(range(len(names))):
        raise ValueError("CatBoost label order changed.")
    cat_probs = catboost.predict_proba(embeddings[val_indices])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(transformer_path)
    transformer = AutoModelForSequenceClassification.from_pretrained(transformer_path)
    transformer.to(device)
    transformer.eval()
    val_texts = [texts[int(idx)] for idx in val_indices]
    val_labels = labels[val_indices]
    tokens = tokenizer(
        val_texts, truncation=True, padding=True, max_length=128,
        return_token_type_ids=False,
    )
    loader = DataLoader(
        Banking77Dataset(tokens, val_labels.tolist()), batch_size=32, shuffle=False,
    )
    batches = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = transformer(**batch).logits
            batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    transformer_probs = np.concatenate(batches, axis=0)
    if cat_probs.shape != transformer_probs.shape or cat_probs.shape[1] != len(names):
        raise ValueError("Classifier probability arrays are misaligned.")
    probabilities = CATBOOST_WEIGHT * cat_probs + TRANSFORMER_WEIGHT * transformer_probs
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid classifier probabilities.")
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    all_fallback = np.flatnonzero(confidence < THRESHOLD)
    selected = select_sample_indices(all_fallback, args.max_samples, args.seed)
    if not selected:
        raise ValueError("No validation fallback examples at this threshold.")

    # Free the encoder before lazy loading the LLM on the 8 GB GPU.
    del transformer, loader, tokens, batch, logits, batches
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Initialization failures must stop the run, not become hundreds of fake OODs.
    llm_tokenizer, llm_model = _load_llm()
    llm_metadata = {
        "model_name": os.environ.get("LLM_MODEL_NAME", LLM_NAME),
        "load_in_4bit": os.environ.get("LLM_LOAD_IN_4BIT", "0") == "1",
        "model_revision": getattr(llm_model.config, "_commit_hash", None),
        "device_map": str(getattr(llm_model, "hf_device_map", llm_model.device)),
    }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir.resolve() / f"llm_fallback_{args.candidate_mode}_{run_id}.json"
    manifest = {
        "run_id": run_id, "candidate_mode": args.candidate_mode,
        "output_protocol": "constrained_intent_json_v1",
        "offline_only": settings["offline_only"],
        "llm": llm_metadata,
        "package_versions": {name: version(name) for name in
                             ("torch", "transformers", "datasets", "numpy", "catboost")},
        "max_samples": args.max_samples, "selection_seed": args.seed,
        "threshold": THRESHOLD, "catboost_weight": CATBOOST_WEIGHT,
        "transformer_weight": TRANSFORMER_WEIGHT,
        "dataset_fingerprint": dataset_fingerprint(texts, labels),
        "index_metadata": index_metadata,
        "catboost_sha256": file_sha256(cat_path),
        "transformer_sha256": file_sha256(transformer_path / "model.safetensors"),
    }
    rows = []
    for position, idx in enumerate(selected, start=1):
        candidates = None
        if args.candidate_mode != "retrieval":
            ranked = np.argsort(-probabilities[idx], kind="stable")[:5]
            candidates = [{"intent": names[int(label)]} for label in ranked]
            if args.candidate_mode == "ensemble-probabilities":
                for item, label in zip(candidates, ranked):
                    item["confidence"] = float(probabilities[idx, label])
        result = resolve_intent_with_llm(
            val_texts[idx], top_k=5, candidates=candidates,
            retrieval_scope="validation",
        )
        truth = names[int(val_labels[idx])]
        row = {
            "dataset_index": int(val_indices[idx]), "text": val_texts[idx],
            "true": truth, "ensemble": names[int(predictions[idx])],
            "confidence": float(confidence[idx]), "llm": result,
            "ensemble_correct": int(predictions[idx]) == int(val_labels[idx]),
            "llm_correct": result["valid"] and result["intent"] == truth,
            "candidate_hit": truth in result["candidates"],
        }
        rows.append(row)
        # Preserve partial results if a long local run is interrupted.
        write_json(output, {**manifest, "complete": False, "samples": rows})
        print(f"{position}/{len(selected)}: {truth} -> {result['intent']} ({result['status']})")
        if not result["valid"]:
            print("Resolver error:", result["error_code"], result["reason"], flush=True)
            print("Partial diagnostic report:", output, flush=True)
            raise RuntimeError(
                f"LLM evaluation stopped at example {position}: "
                f"{result['error_code']}: {result['reason']}. Report: {output}"
            )

    n = len(rows)
    summary = {
        "samples": n, "total_fallback": len(all_fallback),
        "ensemble_accuracy": sum(r["ensemble_correct"] for r in rows) / n,
        "llm_accuracy": sum(r["llm_correct"] for r in rows) / n,
        "candidate_recall_at_5": sum(r["candidate_hit"] for r in rows) / n,
        "corrected": sum(not r["ensemble_correct"] and r["llm_correct"] for r in rows),
        "spoiled": sum(r["ensemble_correct"] and not r["llm_correct"] for r in rows),
        "resolver_errors": sum(not r["llm"]["valid"] for r in rows),
        "out_of_scope": sum(r["llm"]["status"] == "out_of_scope" for r in rows),
    }
    write_json(output, {**manifest, "complete": True, "summary": summary, "samples": rows})
    print(json.dumps(summary, indent=2))
    print("Saved:", output)


if __name__ == "__main__":
    main()
