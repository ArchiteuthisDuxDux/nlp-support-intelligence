"""Development regression report with timings, confusion matrix and human review sheet."""
import csv
import json
import math
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from run_05_docker_check import ROOT
from run_07_docker_verify import request
from run_17_rag_verify import answer
from service.rag import ACTIONS, validate_output


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)] if values else None


def csv_safe(value):
    value = str(value)
    return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


def verify():
    code, health, _ = request("/health/ready")
    assert code == 200 and health["answer_ready"], health
    suite = json.loads((ROOT / "knowledge/service_acceptance.json").read_text(encoding="utf-8"))
    kb = json.loads((ROOT / ".artifacts/knowledge_base/documents.json").read_text(encoding="utf-8"))
    lookup = {d["document_id"]: d for d in kb}
    rows = []
    folder = ROOT / "reports/acceptance" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=True)
    for case in suite["cases"]:
        started = time.monotonic()
        try:
            code, response, headers = answer(case["text"])
            errors = []
            if code == 200:
                try:
                    assert response["status"] in ACTIONS
                    assert response["request_id"] == headers["X-Request-ID"]
                    assert response["auto_response_allowed"] is False and response["requires_human_review"] is True
                    validate_output({"action": response["status"], "claims": response["claims"],
                        "clarification": response["clarification"] or "", "reason": response["reason"]}, kb)
                    for doc in response["sources"]:
                        assert all(doc[key] == lookup[doc["document_id"]][key] for key in lookup[doc["document_id"]])
                    assert response["timings_ms"]["total"] >= response["timings_ms"]["generation"] >= 0
                    assert response["draft_mode"] == "extractive"
                    assert all(c["text"] == c["quote"] for c in response["claims"])
                    if response["status"] in ("out_of_scope", "unsupported"):
                        assert not response["escalate_to_human"] and response["suggested_reply"] is None
                except (AssertionError, KeyError, ValueError, RuntimeError) as error:
                    errors.append(type(error).__name__ + ": " + str(error))
            else:
                errors.append("HTTP " + str(code))
        except Exception as error:
            code, response, errors = None, {}, [type(error).__name__ + ": " + str(error)]
        route_ok = response.get("status") == case["expected_action"]
        source_ok = not case.get("expected_source") or case["expected_source"] in [d["document_id"] for d in response.get("sources", [])]
        rows.append({**case, "http_status": code, "response": response, "seconds": round(time.monotonic() - started, 3),
                     "contract_errors": errors, "route_matches": route_ok, "expected_source_found": bool(source_ok)})
        (folder / "progress.json").write_text(json.dumps({"complete": False, "finished_cases": len(rows), "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(case["id"], response.get("status", "ERROR"), "route:", route_ok, "source:", bool(source_ok), "errors:", errors, flush=True)
    successful = [r["seconds"] for r in rows if r["http_status"] == 200]
    matrix = Counter((r["expected_action"], r["response"].get("status", "technical_error")) for r in rows)
    with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=10) as response:
        metrics = response.read().decode()
    assert "support_http_requests_total" in metrics and "support_rag_outcomes_total" in metrics
    labels = json.loads((ROOT / "data/dataset_infos.json").read_text(encoding="utf-8"))["default"]["features"]["label"]["names"]
    covered = {d["intent"] for d in kb}
    passed = all(not r["contract_errors"] and r["route_matches"] and r["expected_source_found"] for r in rows)
    report = {"development_checks_passed": passed, "human_semantic_review": "pending", "provenance": suite["provenance"],
        "case_count": len(rows), "technical_error_count": sum(r["http_status"] != 200 for r in rows),
        "development_route_match_rate": sum(r["route_matches"] for r in rows) / len(rows),
        "nonbanking_false_escalation_count": sum(r["expected_action"] == "out_of_scope" and r["response"].get("escalate_to_human", False) for r in rows),
        "latency_seconds_success_only": {"n": len(successful), "p50": percentile(successful, .5), "p95": percentile(successful, .95), "method": "nearest_rank; sequential authored requests, not a load test"},
        "confusion_matrix": [{"expected": a, "actual": b, "count": n} for (a, b), n in sorted(matrix.items())],
        "knowledge_coverage": {"article_count": len(kb), "covered_intents": len(covered), "total_classifier_intents": len(labels), "missing_intents": sorted(set(labels) - covered)},
        "health": health, "cases": rows}
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "metrics.prom").write_text(metrics, encoding="utf-8")
    with (folder / "human_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "expected_action", "actual_action", "reply", "sources", "semantic_supported_yes_no", "route_appropriate_yes_no", "notes"])
        for row in rows:
            response = row["response"]
            writer.writerow([csv_safe(v) for v in (row["id"], row["text"], row["expected_action"], response.get("status", "ERROR"), response.get("suggested_reply") or response.get("clarification") or response.get("user_message", ""), ", ".join(d["document_id"] for d in response.get("sources", [])), "", "", "")])
    (folder / "progress.json").write_text(json.dumps({"complete": True, "finished_cases": len(rows)}, indent=2), encoding="utf-8")
    print("Report:", folder, flush=True)
    print("Human semantic review is still required. This is not held-out quality or production readiness.")
    assert passed, "Development acceptance checks failed; inspect saved report."
    return folder


if __name__ == "__main__":
    verify()
