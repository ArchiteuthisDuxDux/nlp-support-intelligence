"""Stage 3/C: real HTTP checks and a documented development-only retrieval pilot."""
import json
from datetime import datetime, timezone
from pathlib import Path
from run_07_docker_verify import request

ROOT = Path(__file__).resolve().parent


def verify():
    status, health, _ = request("/health/ready")
    assert status == 200 and health["ready_for"] in ("classification_and_retrieval", "rag_drafts"), health
    assert health["answer_ready"] == (health["ready_for"] == "rag_drafts")
    status, kb, _ = request("/v1/knowledge")
    expected_count = len(json.loads((ROOT / "knowledge/articles.json").read_text(encoding="utf-8"))["documents"])
    assert status == 200 and kb["documents"] == expected_count
    suite = json.loads((ROOT / "knowledge/retrieval_pilot.json").read_text(encoding="utf-8"))
    results = {}
    for method in ("bm25", "dense", "hybrid"):
        rows = []
        for case in suite["cases"]:
            status, response, headers = request("/v1/retrieve", {
                "text": case["question"], "method": method, "top_k": 5,
            })
            assert status == 200, response
            assert response["kb_version"] == kb["kb_version"]
            assert response["request_id"] == headers["X-Request-ID"]
            assert response["answerability"] == "not_assessed"
            assert not response["scores_are_probabilities"]
            docs = response["documents"]
            ids = [d["document_id"] for d in docs]
            assert len(ids) == len(set(ids)) <= 5
            assert all(d["version"] >= 1 and d["source"].startswith("demo://") for d in docs)
            rank = next((i for i, identifier in enumerate(ids, 1)
                         if identifier in case["relevant_document_ids"]), None)
            rows.append({**case, "rank": rank, "retrieved_ids": ids})
        positive = [r for r in rows if r["answerable"]]
        metrics = {f"hit_at_{k}": sum(r["rank"] is not None and r["rank"] <= k for r in positive) / len(positive)
                   for k in (1, 3, 5)}
        metrics["mrr_at_5"] = sum(1 / r["rank"] if r["rank"] else 0 for r in positive) / len(positive)
        results[method] = {"metrics": metrics, "cases": rows}
        print(method, json.dumps(metrics))
    for body in ({"text": " "}, {"text": "card", "method": "unknown"}, {"text": "card", "top_k": 0}):
        assert request("/v1/retrieve", body)[0] == 422
    if health["ready_for"] != "rag_drafts":
        assert request("/v1/answer", {"text": "How do I activate my card?"})[0] == 503
    folder = ROOT / "reports/retrieval"
    folder.mkdir(exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    path.write_text(json.dumps({
        "passed": True, "kb_version": kb["kb_version"], "suite_provenance": suite["provenance"],
        "answerable_cases": len(positive), "unanswerable_cases": len(rows) - len(positive),
        "unanswerable_detection_evaluated": False, "results": results,
    }, indent=2) + "\n", encoding="utf-8")
    print("PASS: retrieval HTTP contracts; pilot metrics are not a held-out benchmark.")
    print("Report:", path)


if __name__ == "__main__":
    verify()
