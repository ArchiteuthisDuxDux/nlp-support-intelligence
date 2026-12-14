"""Stage 1 / step C: verify real HTTP responses without extra Python packages."""
import json
import urllib.error
import urllib.request


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request("http://127.0.0.1:8000" + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(req, timeout=10)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.loads(response.read()), response.headers


def verify():
    code, body, headers = request("/health/live")
    assert code == 200 and body["status"] == "alive", (code, body)
    assert headers.get("X-Request-ID"), "No request correlation ID"
    code, body, _ = request("/health/ready")
    assert code == 503 and body["status"] == "not_ready", (code, body)
    for payload in ({"text": " "}, {"text": "x" * 4001}, {"text": "card", "unexpected": 1}):
        code, _, _ = request("/v1/answer", payload)
        assert code == 422, code
    code, body, headers = request("/v1/answer", {"text": "Where is my card?"})
    assert code == 503 and body["error"] == "pipeline_not_initialized", (code, body)
    assert body["request_id"] == headers["X-Request-ID"]
    print("PASS: HTTP liveness, honest readiness, input validation, request IDs, explicit unavailable pipeline.")


if __name__ == "__main__":
    verify()
