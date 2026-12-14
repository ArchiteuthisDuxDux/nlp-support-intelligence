"""Check real Docker UI assets and one RAG request; browser interaction is separate."""
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from run_05_docker_check import ROOT
from run_07_docker_verify import request
from run_17_rag_verify import answer


def verify():
    assets = {}
    for route, local, content_type in (("/", "index.html", "text/html"),
        ("/static/app.css", "app.css", "text/css"), ("/static/app.js", "app.js", "javascript")):
        with urllib.request.urlopen("http://127.0.0.1:8000" + route, timeout=10) as response:
            raw = response.read()
            assert response.status == 200 and content_type in response.headers["Content-Type"]
            if route == "/":
                assert "script-src 'self'" in response.headers["Content-Security-Policy"]
                assert response.headers["Cache-Control"] == "no-store"
        expected = (ROOT / "service/static" / local).read_bytes()
        assert raw == expected, "Rebuild Docker: UI asset differs from workspace: " + local
        assets[route] = hashlib.sha256(raw).hexdigest()
    code, health, _ = request("/health/ready")
    assert code == 200 and health["answer_ready"], health
    print("UI files served from Docker, versions match. Testing real RAG...", flush=True)
    code, result, _ = answer("The cash machine kept my card")
    assert code == 200 and result["status"] == "draft", result
    assert not result["auto_response_allowed"] and result["requires_human_review"]
    assert any(d["document_id"] == "kb.card_swallowed" for d in result["sources"])
    folder = ROOT / "reports/ui"
    folder.mkdir(exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    path.write_text(json.dumps({"passed": True, "asset_sha256": assets, "health": health, "rag": result,
        "scope": "Real Docker HTTP/static assets and one RAG request. Does not automate browser interactions or establish model quality."}, indent=2) + "\n", encoding="utf-8")
    print("PASS: UI delivery + real RAG. Report:", path)


if __name__ == "__main__":
    verify()
