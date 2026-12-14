"""Stage 3/A: version existing demo articles and encode documents from local MiniLM."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def build():
    from runtime_config import configure_runtime
    configure_runtime()
    import numpy as np
    from embeddings import get_embedding_model
    source = ROOT / "knowledge/articles.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    documents = payload["documents"]
    ids = set()
    for doc in documents:
        if doc["document_id"] in ids or doc["version"] < 1 or not doc["content"].strip():
            raise ValueError("Invalid document ID/version/content")
        ids.add(doc["document_id"])
        if doc["status"] != "demo_unverified" or doc["approved_for_auto_response"]:
            raise ValueError("This pilot contains only unverified demo documents")
    # One short article is one passage; no arbitrary character cuts.
    texts = [d["title"] + "\n" + d["content"] for d in documents]
    encoder = get_embedding_model()
    for text in texts:
        if len(encoder.tokenizer.encode(text)) > encoder.max_seq_length:
            raise ValueError("Article exceeds MiniLM context; split it into meaningful sections first")
    vectors = encoder.encode(texts, normalize_embeddings=True)
    output = ROOT / ".artifacts/knowledge_base"
    output.mkdir(parents=True, exist_ok=True)
    (output / "documents.json").write_text(json.dumps(documents, indent=2) + "\n", encoding="utf-8")
    np.save(output / "embeddings.npy", vectors)
    from service.retrieval import digest
    files = {name: digest(output / name) for name in ("documents.json", "embeddings.npy")}
    version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "kb_version": "demo-kb-" + version,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "dimension": 384, "files": files, "source_sha256": digest(source),
        "document_count": len(documents), "status": "demo_unverified",
    }, indent=2) + "\n", encoding="utf-8")
    print("Built", len(documents), "versioned articles:", output)
    print("No LLM loaded, no new model downloaded. Knowledge is demonstration-only.")


if __name__ == "__main__":
    build()
