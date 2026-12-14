"""HTTP contract tests; existing study tests can run without service extras."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AVAILABLE = importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx")


@unittest.skipUnless(AVAILABLE, "Install service dependencies to exercise the API")
class ServiceBoundaryTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from service.app import app
        self.client = TestClient(app)

    def test_liveness_is_not_pipeline_readiness(self):
        self.assertEqual(self.client.get("/health/live").status_code, 200)
        response = self.client.get("/health/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "not_ready")

    def test_invalid_requests_are_rejected(self):
        for body in ({}, {"text": " "}, {"text": "x" * 4001}, {"text": "card", "extra": 1}):
            self.assertEqual(self.client.post("/v1/answer", json=body).status_code, 422)

    def test_unavailable_pipeline_never_fabricates_an_answer(self):
        response = self.client.post("/v1/answer", json={"text": "Where is my card?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"], "pipeline_not_initialized")
        self.assertNotIn("answer", response.json())
        self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])

    def test_request_ids_are_distinct_and_present_on_validation_errors(self):
        a = self.client.get("/health/live")
        b = self.client.post("/v1/answer", json={})
        self.assertNotEqual(a.headers["X-Request-ID"], b.headers["X-Request-ID"])

    def test_documented_contract_includes_unavailable_status(self):
        schema = self.client.get("/openapi.json").json()
        self.assertIn("503", schema["paths"]["/v1/answer"]["post"]["responses"])

    def test_public_contract_distinguishes_routes_and_exposes_bounded_metrics(self):
        schema = self.client.get("/openapi.json").json()
        actions = schema["components"]["schemas"]["RagResponse"]["properties"]["status"]["enum"]
        self.assertIn("out_of_scope", actions)
        self.assertIn("unsupported", actions)
        response = self.client.post("/v1/classify", json={"text": " "})
        self.assertIn("X-Response-Time-Ms", response.headers)
        metrics = self.client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn('route="/v1/classify",status="422"', metrics.text)
        self.assertNotIn("request_id", metrics.text)

    def test_rag_errors_have_distinct_status_and_no_fabricated_reply(self):
        from service.app import app
        from service.rag import RagError
        class Backend:
            code, status = "llm_unavailable", 503
            def answer(self, text):
                raise RagError(self.code, self.status)
        backend = Backend()
        old = app.state.rag
        try:
            app.state.rag = backend
            for code, status in (("llm_unavailable", 503), ("llm_busy", 429),
                                 ("llm_timeout", 504), ("llm_invalid_evidence", 502)):
                backend.code, backend.status = code, status
                response = self.client.post("/v1/answer", json={"text": "card"})
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["error"], code)
                self.assertNotIn("suggested_reply", response.json())
                self.assertFalse(response.json()["auto_response_allowed"])
                self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])
        finally:
            app.state.rag = old

    def test_invalid_server_response_becomes_safe_observable_error(self):
        from service.app import app
        class InvalidBackend:
            def answer(self, text):
                return {"status": "draft", "suggested_reply": "sensitive fixture text"}
        old = app.state.rag
        try:
            app.state.rag = InvalidBackend()
            with self.assertLogs("uvicorn.error", level="ERROR") as captured:
                response = self.client.post("/v1/answer", json={"text": "card"})
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json()["error"], "internal_error")
            self.assertNotIn("sensitive fixture text", response.text)
            self.assertNotIn("sensitive fixture text", " ".join(captured.output))
            self.assertEqual(response.headers["X-Request-ID"], response.json()["request_id"])
            self.assertIn('route="/v1/answer",status="500"', self.client.get("/metrics").text)
        finally:
            app.state.rag = old

    def test_retrieval_unavailable_is_not_an_empty_success(self):
        response = self.client.post("/v1/retrieve", json={"text": "card"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"], "retrieval_not_ready")

    def test_retrieval_input_validation(self):
        for body in ({"text": " "}, {"text": "card", "method": "unknown"},
                     {"text": "card", "top_k": 0}, {"text": "card", "top_k": 6}):
            self.assertEqual(self.client.post("/v1/retrieve", json=body).status_code, 422)

    def test_retrieval_preserves_sources_without_claiming_answerability(self):
        from service.app import app
        class Backend:
            def search(self, text, method, top_k):
                return {"kb_version": "fixture", "answerability": "not_assessed",
                        "documents": [{"document_id": "kb.example", "version": 2}]}
        old = app.state.retrieval
        try:
            app.state.retrieval = Backend()
            response = self.client.post("/v1/retrieve", json={"text": "card"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["documents"][0]["version"], 2)
            self.assertEqual(response.json()["answerability"], "not_assessed")
            self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])
        finally:
            app.state.retrieval = old

    def test_classifier_missing_is_not_a_valid_prediction(self):
        response = self.client.post("/v1/classify", json={"text": "card"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"], "classifier_not_ready")

    def test_failed_model_initialization_keeps_readiness_unavailable(self):
        import os
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from service.app import app
        old_error = app.state.classifier_error
        try:
            with patch.dict(os.environ, {"SERVICE_MODE": "classifier"}):
                with patch("service.classifier.ExistingEnsemble", side_effect=FileNotFoundError("fixture missing")):
                    with self.assertLogs(level="ERROR"):
                        with TestClient(app) as client:
                            self.assertEqual(client.get("/health/ready").status_code, 503)
                            self.assertEqual(client.post("/v1/classify", json={"text": "card"}).status_code, 503)
        finally:
            app.state.classifier_error = old_error

    def test_classifier_response_and_readiness_do_not_claim_rag(self):
        from service.app import app
        class Backend:
            model_version = "fixture-v1"
            def classify(self, text):
                return {"intent": "card_arrival", "confidence": .4, "fallback": True,
                        "decision": "review", "candidates": [], "model_version": self.model_version}
        old = app.state.classifier
        try:
            app.state.classifier = Backend()
            response = self.client.post("/v1/classify", json={"text": "card"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["decision"], "review")
            self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])
            ready = self.client.get("/health/ready").json()
            self.assertEqual(ready["ready_for"], "classification")
            self.assertFalse(ready["answer_ready"])
            self.assertEqual(self.client.post("/v1/answer", json={"text": "card"}).status_code, 503)
        finally:
            app.state.classifier = old


if __name__ == "__main__":
    unittest.main()
