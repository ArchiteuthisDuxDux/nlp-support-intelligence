import json
import unittest
from service.rag import LocalLLM, RagError, RagPipeline, validate_output, build_evidence_catalog, resolve_evidence_selection

DOC = {"document_id": "kb.card_swallowed", "content": "The customer may contact the ATM operator about card recovery.",
       "title": "Card retained by an ATM", "intent": "card_swallowed",
       "source": "demo://support/card_swallowed", "version": 1, "requires_human": False}


def output():
    return {"action": "draft", "claims": [{"text": "Contact the ATM operator about recovering the card.",
            "document_id": DOC["document_id"], "quote": DOC["content"]}], "clarification": "", "reason": "ATM retained card"}


class EvidenceTests(unittest.TestCase):
    def test_catalog_selection_cannot_invent_quote_text_or_document(self):
        catalog = build_evidence_catalog([DOC])
        selected = resolve_evidence_selection({"action": "draft", "claims": [{"evidence_id": "e0"}], "clarification": "", "reason": "Relevant"}, catalog)
        self.assertEqual(selected["claims"][0]["quote"], DOC["content"])
        self.assertEqual(validate_output(selected, [DOC]), [DOC])
        with self.assertRaises(RagError):
            resolve_evidence_selection({**selected, "claims": [{"evidence_id": "invented"}]}, catalog)

    def test_valid_quote_preserves_source(self):
        self.assertEqual(validate_output(output(), [DOC]), [DOC])

    def test_unknown_id_or_fabricated_quote_rejected(self):
        for field, value in (("document_id", "kb.fake"), ("quote", "You will receive 5000 dollars immediately."),
                             ("quote", "card")):
            row = output()
            row["claims"][0][field] = value
            with self.assertRaises(RagError):
                validate_output(row, [DOC])

    def test_non_draft_cannot_smuggle_claims(self):
        row = output()
        row["action"] = "escalate"
        with self.assertRaises(RagError):
            validate_output(row, [DOC])

    def test_empty_draft_and_empty_clarification_rejected(self):
        for action in ("draft", "clarify"):
            with self.assertRaises(RagError):
                validate_output({"action": action, "claims": [], "clarification": "", "reason": "Missing"}, [DOC])

    def test_escalation_has_no_citations(self):
        self.assertEqual(validate_output({"action": "escalate", "claims": [], "clarification": "", "reason": "No coverage"}, [DOC]), [])

    def test_out_of_scope_and_unsupported_have_no_claims_or_clarification(self):
        for action in ("out_of_scope", "unsupported"):
            value = {"action": action, "claims": [], "clarification": "", "reason": "No matching instruction"}
            self.assertEqual(validate_output(value, [DOC]), [])
            with self.assertRaises(RagError):
                validate_output({**value, "clarification": "Send your account number"}, [DOC])
            with self.assertRaises(RagError):
                validate_output({**value, "claims": output()["claims"]}, [DOC])

    def test_unexpected_and_wrong_types_rejected(self):
        for row in ([], {**output(), "extra": "unexpected"}, {**output(), "claims": "wrong"}):
            with self.assertRaises(RagError):
                validate_output(row, [DOC])

    def test_exact_quote_does_not_prove_entailment(self):
        row = output()
        row["claims"][0]["text"] = "An unrelated and unsupported conclusion."
        # Explicit limitation: do not call this validator a hallucination detector.
        self.assertEqual(validate_output(row, [DOC]), [DOC])

    def test_model_mismatch_and_truncation_are_errors(self):
        for changes, code in (({"model": "other"}, "llm_model_mismatch"),
                              ({"choices": [{"finish_reason": "length"}]}, "llm_incomplete_output")):
            llm = LocalLLM(model="fixture")
            llm.request = lambda *a, **k: {"model": "fixture", "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output())}}], **changes}
            with self.assertRaises(RagError) as caught:
                llm.generate("card", {}, [DOC])
            self.assertEqual(caught.exception.code, code)

    def test_upstream_http_errors_are_not_ood_or_invalid_evidence(self):
        import urllib.error
        from unittest.mock import Mock
        for status, expected_code, expected_status in ((400, "llm_request_rejected", 502),
                (429, "llm_busy", 429), (503, "llm_unavailable", 503)):
            llm = LocalLLM()
            llm.opener = Mock()
            llm.opener.open.side_effect = urllib.error.HTTPError("http://fixture", status, "fixture", {}, None)
            with self.assertRaises(RagError) as caught:
                llm.request("/chat/completions", {})
            self.assertEqual((caught.exception.code, caught.exception.status), (expected_code, expected_status))

    def test_domain_triage_does_not_receive_closed_world_candidates(self):
        llm = LocalLLM(model="fixture")
        calls = []
        def complete(messages, schema, max_tokens=650):
            calls.append(messages)
            return {"route": "out_of_scope"}
        llm.complete = complete
        row = llm.generate("icecream", {"intent": "wrong_banking_class"}, [DOC])
        self.assertEqual(row["action"], "out_of_scope")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("wrong_banking_class", json.dumps(calls))

    def test_knowledge_uses_catalog_selection_after_triage(self):
        from unittest.mock import Mock
        llm = LocalLLM(model="fixture")
        llm.complete = Mock(side_effect=[{"route": "knowledge"}, {"action": "draft", "claims": [{"evidence_id": "e0"}], "clarification": "", "reason": "Relevant source"}])
        row = llm.generate("ATM retained card", {}, [DOC])
        self.assertEqual(row["claims"][0]["quote"], DOC["content"])
        self.assertEqual(llm.complete.call_count, 2)

    def test_missing_predicted_intent_cannot_borrow_fraud_guidance(self):
        from unittest.mock import Mock
        for text, intent, confidence, unrelated_intent in (
                ("I made a cash withdrawal abroad and was charged an extra fee.",
                 "cash_withdrawal_charge", .702, "cash_withdrawal_not_recognised"),
                ("Why was I charged twice for the same card payment?",
                 "transaction_charged_twice", .975, "card_payment_not_recognised")):
            with self.subTest(intent=intent):
                doc = {**DOC, "intent": unrelated_intent, "document_id": "kb." + unrelated_intent,
                       "requires_human": True}
                classification = {"intent": intent, "confidence": confidence}
                llm = LocalLLM(model="fixture")
                llm.complete = Mock(return_value={"route": "knowledge"})
                classifier = Mock()
                classifier.classify.return_value = classification
                search = Mock()
                search.search.return_value = {"documents": [doc], "kb_version": "fixture"}
                row = RagPipeline(classifier, search, llm).answer(text)
                self.assertEqual(row["status"], "unsupported")
                self.assertEqual(row["classification"], classification)
                self.assertEqual(row["claims"], [])
                self.assertEqual(row["sources"], [])
                self.assertIsNone(row["suggested_reply"])
                self.assertFalse(row["escalate_to_human"])
                llm.complete.assert_called_once()

    def test_confident_knowledge_only_exposes_matching_intent_to_selector(self):
        from unittest.mock import Mock
        unrelated = {**DOC, "intent": "cash_withdrawal_not_recognised",
                     "document_id": "kb.cash_withdrawal_not_recognised"}
        llm = LocalLLM(model="fixture")
        llm.complete = Mock(side_effect=[{"route": "knowledge"}, {
            "action": "draft", "claims": [{"evidence_id": "e0"}],
            "clarification": "", "reason": "Relevant source"}])
        row = llm.generate("ATM retained card", {"intent": "card_swallowed", "confidence": .60}, [unrelated, DOC])
        context = json.loads(llm.complete.call_args_list[1].args[0][1]["content"])
        self.assertEqual([d["document_id"] for d in context["documents"]], [DOC["document_id"]])
        self.assertEqual(row["claims"][0]["document_id"], DOC["document_id"])

    def test_low_confidence_does_not_discard_a_retrieved_instruction(self):
        from unittest.mock import Mock
        llm = LocalLLM(model="fixture")
        llm.complete = Mock(side_effect=[{"route": "knowledge"}, {
            "action": "draft", "claims": [{"evidence_id": "e0"}],
            "clarification": "", "reason": "Relevant source"}])
        row = llm.generate("ATM retained card", {"intent": "another_intent", "confidence": .599}, [DOC])
        self.assertEqual(row["action"], "draft")
        self.assertEqual(row["claims"][0]["document_id"], DOC["document_id"])

    def test_intent_gate_does_not_override_question_only_triage(self):
        from unittest.mock import Mock
        for route in ("out_of_scope", "clarify", "escalate"):
            llm = LocalLLM(model="fixture")
            llm.complete = Mock(return_value={"route": route})
            row = llm.generate("fixture", {"intent": "missing", "confidence": .99}, [DOC])
            self.assertEqual(row["action"], route)
            llm.complete.assert_called_once()


class PipelineTests(unittest.TestCase):
    def pipeline(self):
        class Classifier:
            def classify(self, text):
                return {"intent": "wrong_intent", "candidates": [], "confidence": .3}
        class Search:
            def search(self, text, method, top_k):
                return {"kb_version": "fixture", "documents": [DOC]}
        class LLM:
            model = "fixture"
            def generate(self, *args):
                return output()
        return RagPipeline(Classifier(), Search(), LLM())

    def test_llm_does_not_overwrite_classifier_and_cannot_enable_auto_response(self):
        row = self.pipeline().answer("ATM retained card")
        self.assertEqual(row["classification"]["intent"], "wrong_intent")
        self.assertTrue(row["requires_human_review"])
        self.assertFalse(row["auto_response_allowed"])
        self.assertEqual(row["semantic_support"], "not_verified")
        self.assertEqual(row["suggested_reply"], DOC["content"])
        self.assertEqual(row["claims"][0]["text"], row["claims"][0]["quote"])
        self.assertEqual(row["draft_mode"], "extractive")

    def test_busy_rejected_without_waiting(self):
        pipeline = self.pipeline()
        with pipeline.lock:
            with self.assertRaises(RagError) as caught:
                pipeline.answer("card")
        self.assertEqual(caught.exception.status, 429)

    def test_nonbanking_and_missing_documentation_do_not_escalate(self):
        for action in ("out_of_scope", "unsupported"):
            pipeline = self.pipeline()
            pipeline.llm.generate = lambda *args: {"action": action, "claims": [], "clarification": "", "reason": "No coverage"}
            row = pipeline.answer("fixture")
            self.assertFalse(row["escalate_to_human"])
            self.assertIsNone(row["suggested_reply"])
            self.assertTrue(row["user_message"])
            self.assertEqual(set(row["timings_ms"]), {"classification", "retrieval", "generation", "validation", "total"})

    def test_failure_releases_lock(self):
        pipeline = self.pipeline()
        def fail(*args):
            raise RagError("llm_unavailable")
        pipeline.llm.generate = fail
        for _ in range(2):
            with self.assertRaises(RagError) as caught:
                pipeline.answer("card")
            self.assertEqual(caught.exception.code, "llm_unavailable")


if __name__ == "__main__":
    unittest.main()
