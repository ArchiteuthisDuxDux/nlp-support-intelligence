"""Document retrieval, distinct from BANKING77 utterance/prototype retrieval."""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from threading import Lock


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=.75):
        self.rows = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(row.values()) for row in self.rows]
        self.average = sum(self.lengths) / max(len(texts), 1)
        self.df = Counter(word for row in self.rows for word in row)
        self.k1, self.b = k1, b

    def scores(self, text):
        scores = []
        for row, length in zip(self.rows, self.lengths):
            value = 0.0
            for word in set(tokenize(text)):
                frequency = row.get(word, 0)
                if frequency:
                    idf = math.log1p((len(self.rows) - self.df[word] + .5) / (self.df[word] + .5))
                    value += idf * frequency * (self.k1 + 1) / (
                        frequency + self.k1 * (1 - self.b + self.b * length / self.average))
            scores.append(value)
        return scores


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class KnowledgeSearch:
    def __init__(self, directory=None):
        import numpy as np
        root = Path(__file__).resolve().parents[1]
        directory = Path(directory) if directory else root / "knowledge_base"
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (self.manifest.get("schema_version") != 1 or self.manifest.get("dimension") != 384
                or self.manifest.get("embedding_model") != "sentence-transformers/all-MiniLM-L6-v2"):
            raise ValueError("Knowledge index encoder/schema mismatch")
        for name in ("documents.json", "embeddings.npy"):
            if digest(directory / name) != self.manifest["files"][name]:
                raise ValueError(f"Knowledge artifact hash mismatch: {name}")
        self.documents = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
        self.embeddings = np.load(directory / "embeddings.npy", allow_pickle=False)
        if (self.embeddings.shape != (len(self.documents), 384)
                or not len(self.documents) or not np.isfinite(self.embeddings).all()
                or not np.allclose(np.linalg.norm(self.embeddings, axis=1), 1, atol=1e-4)):
            raise ValueError("Invalid knowledge embeddings")
        ids = [row["document_id"] for row in self.documents]
        if len(set(ids)) != len(ids) or self.manifest["document_count"] != len(ids):
            raise ValueError("Duplicate knowledge document IDs")
        for doc in self.documents:
            if (doc["version"] < 1 or not doc["source"] or not doc["title"].strip()
                    or not doc["content"].strip() or doc["status"] != "demo_unverified"
                    or doc["approved_for_auto_response"]):
                raise ValueError("Invalid or unexpectedly approved demo knowledge")
        self.bm25 = BM25([d["title"] + "\n" + d["content"] for d in self.documents])
        sys.path.insert(0, str(root / "src"))
        from embeddings import get_embedding_model
        self.encoder = get_embedding_model()
        self.lock = Lock()

    def search(self, text, method="dense", top_k=3):
        import numpy as np
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query must not be blank")
        if method not in ("bm25", "dense", "hybrid") or not 1 <= top_k <= 5:
            raise ValueError("Invalid retrieval options")
        lexical = self.bm25.scores(text)
        if method != "bm25":
            with self.lock:
                query = self.encoder.encode([text], normalize_embeddings=True)[0]
            dense = self.embeddings @ query
        if method == "bm25":
            scores, kind = lexical, "bm25"
        elif method == "dense":
            scores, kind = dense, "cosine_similarity"
        else:
            # A zero lexical match contributes no fabricated ranking signal.
            scores = np.zeros(len(self.documents))
            for values in (lexical, dense):
                if not any(float(x) != 0 for x in values):
                    continue
                for rank, idx in enumerate(sorted(range(len(values)), key=lambda i: (-float(values[i]), i)), 1):
                    scores[idx] += 1 / (60 + rank)
            kind = "reciprocal_rank_fusion"
        ranked = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:top_k]
        return {
            "kb_version": self.manifest["kb_version"], "method": method,
            "score_kind": kind, "scores_are_probabilities": False,
            "answerability": "not_assessed", "knowledge_status": "demo_unverified",
            "documents": [{**self.documents[i], "score": float(scores[i])} for i in ranked],
        }
