"""Stage 2/A: validate local assets and prepare read-only Docker mounts."""
import hashlib
import json
import os
from pathlib import Path
from run_05_docker_check import ROOT, preflight


def prepare():
    home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    hub = Path(os.environ.get("HF_HUB_CACHE", str(home / "hub")))
    # Normalize filesystem paths, never copy or download the HF cache.
    hub = hub.expanduser().resolve()
    minilm = hub / "models--sentence-transformers--all-MiniLM-L6-v2"
    if not minilm.is_dir():
        raise FileNotFoundError(f"MiniLM cache missing: {minilm}")
    names = ["models/catboost_minilm_final.cbm", "data/dataset_infos.json"]
    names += ["src/predict_intent.py", "src/embeddings.py", "src/pipeline_utils.py", "src/runtime_config.py"]
    names += [str(p.relative_to(ROOT)).replace("\\", "/") for p in
              (ROOT / "models/distilbert_banking77_final").glob("*") if p.is_file()]
    if not (ROOT / "models/distilbert_banking77_final/model.safetensors").exists():
        raise FileNotFoundError("Final DistilBERT checkpoint is missing")
    files = {}
    for name in sorted(names):
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        files[name] = digest.hexdigest()
    version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    output = ROOT / ".artifacts"
    output.mkdir(exist_ok=True)
    (output / "classifier_manifest.json").write_text(json.dumps({
        "model_version": "banking77-ensemble-" + version, "files": files,
    }, indent=2) + "\n", encoding="utf-8")
    path = hub.as_posix()
    if any(c in path for c in ('\n', '\r', "'")):
        raise ValueError("Unsupported cache path characters")
    (ROOT / ".env.docker").write_text("HF_HUB_CACHE_DIR='" + path + "'\n", encoding="utf-8")
    print("Prepared read-only mounts and model version:", version)
    print("No model weights were downloaded or copied.")


def compose_args():
    return ["compose", "--env-file", ".env.docker", "-f", "compose.yaml", "-f", "compose.ml.yaml"]


if __name__ == "__main__":
    prepare()
    preflight()
