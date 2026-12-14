"""Optional CPU numeric checks; no Hugging Face model downloads or GPU."""
import contextlib
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class NumericPipelineTests(unittest.TestCase):
    def test_existing_prototype_ranking_matches_original_formula(self):
        import numpy as np
        import retrieve_context as retrieval
        from pipeline_utils import index_paths
        paths = index_paths()
        prototypes = np.load(paths["prototypes"], allow_pickle=False)
        documents = json.loads(paths["documents"].read_text(encoding="utf-8"))
        query = np.load(ROOT / "data/banking77_train_minilm.npy", allow_pickle=False)[0]
        scores = prototypes @ query
        expected, seen = [], set()
        for idx in np.argsort(scores)[::-1]:
            name = documents[int(idx)]["intent"]
            if name not in seen:
                expected.append(name)
                seen.add(name)
            if len(expected) == 5:
                break
        encoder = types.SimpleNamespace(encode=lambda *args, **kwargs: np.array([query]))
        retrieval._load_index.cache_clear()
        with patch.object(retrieval, "get_embedding_model", return_value=encoder):
            actual = retrieval.retrieve_context("vector fixture", 5)
            filtered = retrieval.retrieve_context(
                "vector fixture", 2, candidate_intents=list(reversed(expected[:2])),
            )
        self.assertEqual([r["intent"] for r in actual], expected)
        self.assertEqual([r["intent"] for r in filtered], list(reversed(expected[:2])))
        self.assertEqual([r["rank"] for r in actual], [1, 2, 3, 4, 5])
        self.assertTrue(all(np.isfinite(r["score"]) for r in actual))

    def test_probability_blend_matches_legacy_inference(self):
        import numpy as np
        import predict_intent as predictor

        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)
            def __getitem__(self, idx):
                return Tensor(self.value[idx])
            def cpu(self):
                return self
            def numpy(self):
                return self.value

        cat = np.full(77, 0.4 / 76)
        cat[11] = 0.6
        trans = np.full(77, 0.8 / 76)
        trans[12] = 0.2
        fake_torch = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            softmax=lambda logits, dim: Tensor(trans.reshape(1, -1)),
        )
        cat_model = types.SimpleNamespace(predict_proba=lambda value: cat.reshape(1, -1))
        token = types.SimpleNamespace(to=lambda device: "token")
        tokenizer = lambda *args, **kwargs: {"input_ids": token}
        transformer = lambda **kwargs: types.SimpleNamespace(logits="logits")
        encoder = types.SimpleNamespace(encode=lambda *args, **kwargs: np.zeros((1, 384)))
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with patch.object(predictor, "_load_models",
                              return_value=(cat_model, tokenizer, transformer, "cpu")):
                with patch.object(predictor, "get_embedding_model", return_value=encoder):
                    actual = predictor.predict_probabilities("Where is my card?")
        np.testing.assert_array_equal(actual, 0.8 * cat + 0.2 * trans)


@unittest.skipUnless(HAS_PANDAS, "pandas is not installed")
class FeatureTests(unittest.TestCase):
    def test_card_feature_uses_whole_word_and_preserves_feature_schema(self):
        from features import build_text_features
        features = build_text_features(["CARD!", "cad", "postcard", "a card"])
        self.assertEqual(features["contains_card"].tolist(), [1, 0, 0, 1])
        self.assertIn("uppercase_cunt", features.columns)
        self.assertEqual(features["uppercase_cunt"].tolist(), [4, 0, 0, 0])
        self.assertEqual(len(features.columns), 9)


if __name__ == "__main__":
    unittest.main()
