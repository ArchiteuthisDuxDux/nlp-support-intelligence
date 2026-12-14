"""Stage 2/C: test the actual container's model predictions and honest readiness."""
import json
from pathlib import Path
from run_07_docker_verify import request

if __name__ == "__main__":
    code, body, _ = request("/health/ready")
    assert code == 200 and body["ready_for"] in ("classification", "classification_and_retrieval", "rag_drafts"), (code, body)
    rag_enabled = body["ready_for"] == "rag_drafts"
    assert body["answer_ready"] == rag_enabled
    version = body["model_version"]
    fixtures = [
        ("Why was my card declined?", "declined_card_payment", False, 0.8777442281),
        ("Where is my transfer?", "balance_not_updated_after_bank_transfer", True, 0.4116487112),
        ("I want to change my PIN", "change_pin", False, 0.9886447506),
    ]
    rows = []
    for text, intent, fallback, expected_confidence in fixtures:
        code, result, headers = request("/v1/classify", {"text": text})
        assert code == 200, result
        assert result["intent"] == intent and result["fallback"] == fallback, result
        assert abs(result["confidence"] - expected_confidence) < 0.005, result
        assert result["model_version"] == version
        assert result["request_id"] == headers["X-Request-ID"]
        assert len(result["candidates"]) == 5
        rows.append(result)
    code, body, _ = request("/v1/classify", {"text": " "})
    assert code == 422
    if not rag_enabled:
        code, body, _ = request("/v1/answer", {"text": "Where is my card?"})
        assert code == 503 and body["error"] == "pipeline_not_initialized"
    output = Path(__file__).parent / "reports/stage2_verification.json"
    output.write_text(json.dumps({"passed": True, "model_version": version, "samples": rows}, indent=2), encoding="utf-8")
    print("PASS: Docker classifier matches baseline (confidence tolerance 0.005). RAG checked separately by script 17.")
