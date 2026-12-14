"""CPU-only portable contract suite for CI. No cached models or datasets needed."""
import importlib.util
import sys
import unittest
from pathlib import Path


def main():
    if not all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")):
        raise RuntimeError("Core HTTP checks require requirements-service.lock.txt. CI installs it; no GPU/ML dependencies needed.")
    suite = unittest.TestSuite()
    for pattern in ("test_rag.py", "test_metrics.py", "test_service_boundary.py", "test_operator_ui.py", "test_docker_llm_config.py", "test_demo_knowledge.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(Path(__file__).parent / "tests"), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
