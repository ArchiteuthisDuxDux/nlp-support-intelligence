"""Regression checks that need no downloaded models or third-party packages."""
import csv
import importlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import llm_intent_resolver as resolver
import pipeline_utils as utils
import predict_intent as predictor


class ImportTests(unittest.TestCase):
    def test_inference_and_manual_checks_do_not_import_ml(self):
        code = """
import builtins, sys
sys.path.insert(0, sys.argv[1])
original = builtins.__import__
blocked = {'torch', 'numpy', 'datasets', 'catboost', 'transformers', 'sentence_transformers'}
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in blocked:
        raise AssertionError('Eager ML import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import embeddings, predict_intent, retrieve_context, llm_intent_resolver
import test_llm_intent, test_reranker, test_transformer_model
sys.path.insert(0, sys.argv[2])
import project_workflow, run_01_check, run_02_build_validation, run_03_test_llm, run_04_compare_llm
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(ROOT / "src"), str(ROOT)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class PredictionTests(unittest.TestCase):
    def test_original_response_keys_and_threshold_boundary(self):
        for confidence, fallback in [(0.5999, True), (0.60, False), (0.95, False)]:
            probabilities = [(1 - confidence) / 76] * 77
            probabilities[11] = confidence
            with patch.object(predictor, "predict_probabilities", return_value=probabilities):
                result = predictor.predict_intent("Where is my card?")
            self.assertEqual(set(result), {"intent", "confidence", "fallback"})
            self.assertEqual(result["intent"], "card_arrival")
            self.assertEqual(result["confidence"], confidence)
            self.assertEqual(result["fallback"], fallback)

    def test_candidates_use_classifier_ranking_and_exact_labels(self):
        probabilities = [0.0] * 77
        probabilities[51], probabilities[53], probabilities[11] = 0.6, 0.3, 0.1
        with patch.object(predictor, "predict_probabilities", return_value=probabilities):
            result = predictor.predict_candidates("Missing refund", 2)
        self.assertEqual(result, [
            {"intent": "Refund_not_showing_up", "confidence": 0.6},
            {"intent": "reverted_card_payment?", "confidence": 0.3},
        ])

    def test_bad_inputs_fail_before_model_loading(self):
        with patch.object(predictor, "predict_probabilities") as predict:
            for query in ("", "  ", None, 123):
                with self.assertRaises(ValueError):
                    predictor.predict_intent(query)
            for value in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    predictor.predict_candidates("card", value)
            predict.assert_not_called()


class ResolverTests(unittest.TestCase):
    def test_nested_and_fenced_json(self):
        parsed = resolver.extract_json(
            '```json\n{"intent":"card_arrival","reason":"a } b","detail":{"x":1}}\n```'
        )
        self.assertEqual(parsed["detail"], {"x": 1})
        self.assertEqual(parsed["reason"], "a } b")

    def test_malformed_or_wrong_json_is_technical_failure(self):
        for raw in ('[]', 'null', '{} {}', '{"intent":', '{"intent":12}',
                    '{"intent":"card_arrival","reason":12}'):
            result = resolver.parse_intent_response(raw, ["card_arrival"])
            self.assertFalse(result["valid"])
            self.assertIsNone(result["intent"])
            self.assertEqual(result["status"], "resolver_error")

    def test_label_normalization_preserves_exact_dataset_spelling(self):
        result = resolver.parse_intent_response(
            '{"intent":"REVERTED-CARD-PAYMENT","reason":"reversed"}',
            ["reverted_card_payment?"],
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["intent"], "reverted_card_payment?")

    def test_unknown_label_is_not_out_of_scope(self):
        result = resolver.parse_intent_response(
            '{"intent":"invented_intent"}', ["card_arrival"],
        )
        self.assertEqual(result["error_code"], "invalid_intent")
        self.assertIsNone(result["intent"])

    def test_explicit_out_of_scope_remains_a_valid_decision(self):
        result = resolver.parse_intent_response(
            '{"intent":"out_of_scope","reason":"unrelated"}', ["card_arrival"],
        )
        self.assertEqual(result["intent"], "out_of_scope")
        self.assertEqual(result["status"], "out_of_scope")
        self.assertTrue(result["valid"])

    def test_classifier_candidates_and_scores_reach_prompt(self):
        retrieved = [{"intent": "card_arrival", "text": "Where is my card?"}]
        with patch.object(resolver, "retrieve_context", return_value=retrieved) as retrieve:
            with patch.object(resolver, "_generate", return_value='{"intent":"card_arrival"}') as generate:
                result = resolver.resolve_intent_with_llm(
                    "Still waiting", candidates=[{"intent": "card_arrival", "confidence": 0.42}],
                    retrieval_scope="validation",
                )
        self.assertTrue(result["valid"])
        self.assertIn("0.4200", generate.call_args.args[0][1]["content"])
        self.assertEqual(retrieve.call_args.kwargs["scope"], "validation")
        self.assertEqual(retrieve.call_args.kwargs["candidate_intents"], ["card_arrival"])
        self.assertEqual(generate.call_args.kwargs["allowed_intents"], ["card_arrival", "out_of_scope"])

    def test_generation_failure_is_not_out_of_scope(self):
        with patch.object(resolver, "retrieve_context",
                          return_value=[{"intent": "card_arrival", "text": "card"}]):
            with patch.object(resolver, "_generate", side_effect=RuntimeError("GPU unavailable")):
                result = resolver.resolve_intent_with_llm("card")
        self.assertEqual(result["error_code"], "generation_error")
        self.assertIsNone(result["intent"])

    def test_index_failure_is_not_hidden_by_generation_fallback(self):
        with patch.object(resolver, "retrieve_context", side_effect=ValueError("Stale index")):
            with patch.object(resolver, "_generate") as generate:
                with self.assertRaisesRegex(ValueError, "Stale index"):
                    resolver.resolve_intent_with_llm("card")
                generate.assert_not_called()


class ProvenanceTests(unittest.TestCase):
    def metadata(self):
        return {
            "schema_version": 1, "scope": "validation", "split_seed": 42,
            "validation_size": 0.2, "dataset_fingerprint": "dataset",
            "embedding_model": utils.MINILM_MODEL_NAME, "fit_indices": [0, 2],
        }

    def test_disjoint_partition_is_accepted(self):
        utils.validate_index_metadata(self.metadata(), "dataset", [0, 2], [1, 3])

    def test_full_train_stale_or_leaking_index_is_rejected(self):
        for change in (
            {"scope": "train"}, {"fit_indices": [0, 1, 2]},
            {"fit_indices": [0, 0, 2]}, {"dataset_fingerprint": "different"},
            {"split_seed": 13}, {"embedding_model": "different"},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    utils.validate_index_metadata(
                        {**self.metadata(), **change}, "dataset", [0, 2], [1, 3],
                    )

    def test_changed_artifact_hash_is_rejected(self):
        with patch.object(utils, "file_sha256", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Stale or modified"):
                utils.verify_index_files(
                    {"prototypes": Path("prototype"), "labels": Path("labels")},
                    {"prototypes_sha256": "expected", "labels_sha256": "expected"},
                )

    def test_partial_or_modified_documents_are_rejected(self):
        paths = {
            "metadata": unittest.mock.Mock(),
            "documents": unittest.mock.Mock(),
        }
        paths["metadata"].exists.return_value = True
        metadata = {**self.metadata(), "dataset_fingerprint":
                    utils.dataset_fingerprint(["a", "b", "c", "d"], [0, 1, 0, 1])}
        paths["metadata"].read_text.return_value = json.dumps(metadata)
        for document in (
            {"intent_id": 0, "examples": ["a"], "source_indices": [1]},
            {"intent_id": 0, "examples": ["changed"], "source_indices": [0]},
            {"intent_id": 0, "examples": ["a"]},
        ):
            paths["documents"].read_text.return_value = json.dumps([document])
            with patch.object(utils, "index_paths", return_value=paths):
                with patch.object(utils, "verify_index_files"):
                    with self.assertRaises(ValueError):
                        utils.verify_validation_index(
                            ["a", "b", "c", "d"], [0, 1, 0, 1], [0, 2], [1, 3],
                        )

    def test_random_subset_is_repeatable_and_all_is_default(self):
        items = list(range(200))
        subset = utils.select_sample_indices(items, 50)
        self.assertEqual(subset, utils.select_sample_indices(items, 50))
        self.assertEqual(len(set(subset)), 50)
        self.assertNotEqual(subset, items[:50])
        self.assertEqual(utils.select_sample_indices(items), items)
        with self.assertRaises(ValueError):
            utils.select_sample_indices(items, -1)


class ReportTests(unittest.TestCase):
    def test_validation_reports_are_rectangular_with_one_header(self):
        for name in ("validation_results.csv", "ensemble_validation_legacy.csv"):
            with (ROOT / "reports" / name).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(len(row) == len(rows[0]) for row in rows))
            self.assertEqual(sum(row[0] == "model" for row in rows), 1)

    def test_historical_predictions_still_match_final_ensemble_report(self):
        with (ROOT / "reports/confidence_analysis.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        with (ROOT / "reports/final_test_results.csv").open(newline="", encoding="utf-8") as handle:
            report = next(row for row in csv.DictReader(handle) if row["model"].startswith("Ensemble"))
        self.assertEqual(len(rows), 3080)
        correct = sum(row["true_label"] == row["predicted_label"] for row in rows)
        self.assertAlmostEqual(correct / len(rows), float(report["accuracy"]))


if __name__ == "__main__":
    unittest.main()
