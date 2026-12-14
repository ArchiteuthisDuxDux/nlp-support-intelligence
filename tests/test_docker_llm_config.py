import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run_19_llm_docker_prepare as module


class DockerLLMConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = self.root / "cached.gguf"
        self.model.write_bytes(b"GGUF" + b"test fixture only")
        self.config = {"model_file": str(self.model), "image": "ghcr.io/ggml-org/llama.cpp:server-cuda",
                       "gpu_layers": 28, "context_size": 4096, "threads": 6}

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        (self.root / "docker_llm_config.json").write_text(json.dumps(self.config))
        with patch.object(module, "ROOT", self.root):
            return module.load_config()

    def test_existing_local_file_and_hash(self):
        _, path = self.load()
        self.assertEqual(path, self.model.resolve())
        self.assertEqual(module.sha256(path), hashlib.sha256(self.model.read_bytes()).hexdigest())

    def test_missing_model_never_triggers_download(self):
        self.model.unlink()
        with patch.object(module.subprocess, "run") as run:
            with self.assertRaises(FileNotFoundError):
                self.load()
            run.assert_not_called()

    def test_invalid_magic_rejected(self):
        self.model.write_bytes(b"not a model")
        with self.assertRaises(ValueError):
            self.load()

    def test_zero_gpu_layers_and_untrusted_image_rejected(self):
        self.config["gpu_layers"] = 0
        with self.assertRaises(ValueError):
            self.load()
        self.config["gpu_layers"] = 28
        self.config["image"] = "unrelated/image:latest"
        with self.assertRaises(ValueError):
            self.load()


if __name__ == "__main__":
    unittest.main()
