"""Structured generation and direct-run configuration regression checks."""
import json
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_intent_resolver import build_output_trie, extract_json
from runtime_config import configure_runtime, load_settings
import runtime_config


class CharacterTokenizer:
    eos_token_id = 9999

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


class StructuredOutputTests(unittest.TestCase):
    def test_every_candidate_has_a_complete_json_and_eos_path(self):
        tokenizer = CharacterTokenizer()
        labels = ["pending_transfer", "pending_card_payment", "reverted_card_payment?", "out_of_scope"]
        trie = build_output_trie(tokenizer, labels)
        for label in labels:
            text = json.dumps({"intent": label}, separators=(",", ":"))
            tokens = tokenizer.encode(text)
            for position, token in enumerate(tokens):
                self.assertIn(token, trie.next_tokens(tokens[:position]))
            self.assertEqual(trie.next_tokens(tokens), [tokenizer.eos_token_id])
            self.assertGreaterEqual(trie.maximum_length, len(tokens) + 1)
            self.assertEqual(extract_json(text)["intent"], label)

    def test_free_reason_text_cannot_follow_a_valid_label(self):
        tokenizer = CharacterTokenizer()
        trie = build_output_trie(tokenizer, ["receiving_money"])
        text = '{"intent":"receiving_money"}'
        # A long reason caused the real 120-token truncation regression.
        after_value = tokenizer.encode(text[:-1])
        self.assertEqual(trie.next_tokens(after_value), [ord("}")])
        with self.assertRaises(ValueError):
            trie.next_tokens(after_value + [ord(",")])

    def test_unknown_label_path_is_rejected(self):
        tokenizer = CharacterTokenizer()
        trie = build_output_trie(tokenizer, ["card_arrival"])
        with self.assertRaises(ValueError):
            trie.next_tokens(tokenizer.encode('{"intent":"invented'))

    def test_original_truncated_response_is_not_silently_repaired(self):
        with self.assertRaises(ValueError):
            extract_json('{"intent":"receiving_money","reason":"unfinished')


class SettingsTests(unittest.TestCase):
    def test_offline_and_four_bit_settings_are_applied_without_shell(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
                runtime_config, "load_settings", return_value=dict(runtime_config.DEFAULTS)):
            settings = configure_runtime()
            self.assertTrue(settings["offline_only"])
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_DATASETS_OFFLINE"], "1")
            self.assertEqual(os.environ["LLM_LOAD_IN_4BIT"], "1")
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")

    def test_settings_reject_invalid_types_and_unknown_keys(self):
        for supplied in ({"offline_only": "false"}, {"max_llm_samples": -1},
                         {"candidate_modes": ["retrieval", "retrieval"]},
                         {"typo_in_setting": True}, {"sample_seed": True}):
            with patch.object(Path, "exists", return_value=True):
                with patch.object(Path, "read_text", return_value=json.dumps(supplied)):
                    with self.assertRaises(ValueError):
                        load_settings(Path("settings-fixture.json"))

    def test_vscode_entries_use_study_and_real_numbered_scripts(self):
        launch = json.loads((ROOT / ".vscode/launch.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(launch["configurations"]), 4)
        for configuration in launch["configurations"]:
            self.assertEqual(configuration["type"], "debugpy")
            self.assertEqual(configuration["python"], r"D:\Dev\envs\study\python.exe")
            script = configuration["program"].replace("${workspaceFolder}", str(ROOT))
            self.assertTrue(Path(script).is_file())


@unittest.skipUnless(importlib.util.find_spec("datasets") and importlib.util.find_spec("pyarrow"),
                     "datasets/pyarrow are not installed")
class OfflineDatasetTests(unittest.TestCase):
    def test_existing_parquet_loads_without_builder_or_hub_request(self):
        from pipeline_utils import load_banking77, load_label_names
        with patch("datasets.load_dataset", side_effect=AssertionError("Dataset builder called")):
            with patch("huggingface_hub.HfApi.dataset_info", side_effect=AssertionError("Hub request")):
                train = load_banking77("train")
                test = load_banking77("test")
        self.assertEqual(len(train), 10003)
        self.assertEqual(len(test), 3080)
        self.assertEqual(train.features["label"].names, load_label_names())


if __name__ == "__main__":
    unittest.main()
