"""Project settings shared by direct Python, VS Code and CLI launches."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "run_config.json"
DEFAULTS = {
    "offline_only": True,
    "llm_model_name": "Qwen/Qwen3-4B-Instruct-2507",
    "llm_load_in_4bit": True,
    "max_llm_samples": 50,
    "sample_seed": 42,
    "candidate_modes": ["retrieval", "ensemble", "ensemble-probabilities"],
}


def load_settings(path=CONFIG_PATH):
    path = Path(path)
    supplied = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("run_config.json must be an object with known settings only.")
    settings = {**DEFAULTS, **supplied}
    for key in ("offline_only", "llm_load_in_4bit"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"{key} must be true or false.")
    for key in ("max_llm_samples", "sample_seed"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    if not isinstance(settings["llm_model_name"], str) or not settings["llm_model_name"].strip():
        raise ValueError("llm_model_name must be a non-empty string.")
    modes = settings["candidate_modes"]
    if (not isinstance(modes, list) or not modes
            or any(mode not in ("retrieval", "ensemble", "ensemble-probabilities") for mode in modes)
            or len(modes) != len(set(modes))):
        raise ValueError("candidate_modes must contain unique supported modes.")
    return settings


def configure_runtime():
    """Set these before importing torch, NumPy, datasets or the Hub client."""
    settings = load_settings()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    offline = "1" if settings["offline_only"] else "0"
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[name] = offline
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["LLM_MODEL_NAME"] = settings["llm_model_name"]
    os.environ["LLM_LOAD_IN_4BIT"] = "1" if settings["llm_load_in_4bit"] else "0"
    return settings
