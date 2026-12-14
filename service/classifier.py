"""Adapter around the existing inference implementation, not a second model."""
import hashlib
import json
import sys
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]


class ExistingEnsemble:
    def __init__(self):
        manifest = json.loads((ROOT / "classifier_manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            path = (ROOT / name).resolve()
            if ROOT not in path.parents:
                raise ValueError("Invalid artifact path")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Artifact hash mismatch: {name}")
        sys.path.insert(0, str(ROOT / "src"))
        import predict_intent as inference
        from pipeline_utils import load_label_names
        self.inference = inference
        self.names = load_label_names()
        self.model_version = manifest["model_version"]
        self.lock = Lock()
        inference.predict_probabilities("Why was my card declined?")

    def classify(self, text):
        with self.lock:
            probs = self.inference.predict_probabilities(text)
        ranked = sorted(range(len(probs)), key=lambda idx: -float(probs[idx]))
        confidence = float(probs[ranked[0]])
        fallback = confidence < self.inference.CONFIDENCE_THRESHOLD
        return {
            "intent": self.names[ranked[0]], "confidence": confidence,
            "fallback": fallback, "decision": "review" if fallback else "classified",
            "candidates": [{"intent": self.names[idx], "confidence": float(probs[idx])}
                           for idx in ranked[:5]],
            "model_version": self.model_version,
            "confidence_calibrated": False,
        }
