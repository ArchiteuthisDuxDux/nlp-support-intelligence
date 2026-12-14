import json
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from service.retrieval import BM25


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed")
class IndexIntegrityTests(unittest.TestCase):
    def test_wrong_encoder_is_rejected_before_loading_model(self):
        from service.retrieval import KnowledgeSearch
        metadata = {"schema_version": 1, "dimension": 768, "embedding_model": "another-encoder"}
        with patch.object(Path, "read_text", return_value=json.dumps(metadata)):
            with self.assertRaisesRegex(ValueError, "encoder/schema"):
                KnowledgeSearch(Path("fixture"))

    def test_modified_index_is_rejected_before_loading_model(self):
        from service.retrieval import KnowledgeSearch
        metadata = {"schema_version": 1, "dimension": 384,
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "files": {"documents.json": "expected", "embeddings.npy": "expected"}}
        with patch.object(Path, "read_text", return_value=json.dumps(metadata)):
            with patch("service.retrieval.digest", return_value="modified"):
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    KnowledgeSearch(Path("fixture"))


class BM25Tests(unittest.TestCase):
    def test_exact_term_prefers_matching_document(self):
        scores = BM25(["card activation", "cash withdrawal", "cash ATM"]).scores("activation")
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[1], 0)

    def test_unknown_terms_produce_no_lexical_signal(self):
        self.assertEqual(BM25(["card", "cash"]).scores("spaceship"), [0, 0])

    def test_repeated_query_words_do_not_inflate_scores(self):
        index = BM25(["card card", "cash"])
        self.assertEqual(index.scores("card"), index.scores("card card"))


class KnowledgeFixturesTests(unittest.TestCase):
    def test_pilot_references_existing_documents_without_duplicate_questions(self):
        documents = json.loads((ROOT / "knowledge/articles.json").read_text())["documents"]
        ids = {d["document_id"] for d in documents}
        self.assertEqual(len(ids), len(documents))
        cases = json.loads((ROOT / "knowledge/retrieval_pilot.json").read_text())["cases"]
        self.assertEqual(len({c["question"] for c in cases}), len(cases))
        for case in cases:
            self.assertLessEqual(set(case["relevant_document_ids"]), ids)
            self.assertEqual(bool(case["relevant_document_ids"]), case["answerable"])
        self.assertTrue(all(not d["approved_for_auto_response"] for d in documents))
