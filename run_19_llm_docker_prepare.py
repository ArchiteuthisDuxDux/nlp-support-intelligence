"""Validate the existing GGUF, pin llama.cpp image and prove Docker GPU access."""
import hashlib
import json
import subprocess
from pathlib import Path
from run_05_docker_check import ROOT, preflight
from run_09_ml_prepare import prepare as prepare_classifier

MANIFEST = ROOT / ".artifacts/llm_docker_manifest.json"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_config():
    config = json.loads((ROOT / "docker_llm_config.json").read_text(encoding="utf-8"))
    if set(config) != {"model_file", "image", "gpu_layers", "context_size", "threads"}:
        raise ValueError("Unexpected Docker LLM config keys")
    for key, low, high in (("gpu_layers", 1, 40), ("context_size", 2048, 8192), ("threads", 1, 32)):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"Invalid {key}")
    if not isinstance(config["image"], str) or not config["image"].startswith("ghcr.io/ggml-org/llama.cpp:"):
        raise ValueError("Use an official llama.cpp runtime image")
    model = Path(config["model_file"]).expanduser().resolve(strict=True)
    if not model.is_file() or model.suffix.lower() != ".gguf":
        raise ValueError("model_file must point to an existing GGUF")
    with model.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF magic")
    if any(c in str(model) for c in ("\n", "\r", "'", "$")):
        raise ValueError("Unsupported model path characters")
    return config, model


def compose_args():
    return ["compose", "--env-file", ".env.docker", "--env-file", ".env.llm.docker",
            "-f", "compose.yaml", "-f", "compose.ml.yaml", "-f", "compose.retrieval.yaml", "-f", "compose.llm.yaml"]


def prepare():
    config, model = load_config()
    print("Using existing GGUF (no download):", model, flush=True)
    print("Checking SHA256 of existing weights...", flush=True)
    model_hash = sha256(model)
    prepare_classifier()
    docker = preflight()
    previous = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    # Keep the first resolved digest across later runs; do not silently update runtime.
    image = previous.get("image_digest") if previous.get("image_tag") == config["image"] else config["image"]
    inspect = subprocess.run([docker, "image", "inspect", image], capture_output=True, text=True)
    if inspect.returncode:
        print("Downloading runtime image only; GGUF stays on disk.", flush=True)
        subprocess.run([docker, "pull", image], check=True)
        inspect = subprocess.run([docker, "image", "inspect", image], capture_output=True, text=True, check=True)
    info = json.loads(inspect.stdout)[0]
    digests = [d for d in info.get("RepoDigests", []) if d.startswith("ghcr.io/ggml-org/llama.cpp@sha256:")]
    if not digests:
        raise RuntimeError("Official image digest is missing")
    image_digest = image if "@sha256:" in image else digests[0]
    gpu = subprocess.run([docker, "run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", image_digest,
        "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60)
    if gpu.returncode:
        raise RuntimeError("Docker NVIDIA GPU check failed. Check Docker Desktop WSL2/GPU support.\n" + gpu.stderr)
    print("Docker GPU:", gpu.stdout.strip(), flush=True)
    environment = {
        "MISTRAL_GGUF_PATH": model.as_posix(), "LLAMA_CPP_IMAGE": image_digest,
        "LLM_GPU_LAYERS": str(config["gpu_layers"]), "LLM_CONTEXT_SIZE": str(config["context_size"]),
        "LLM_THREADS": str(config["threads"]),
    }
    (ROOT / ".env.llm.docker").write_text("".join(f"{key}='{value}'\n" for key, value in environment.items()), encoding="utf-8")
    manifest = {"schema_version": 1, "model_path": str(model), "model_bytes": model.stat().st_size,
                "model_sha256": model_hash, "image_tag": config["image"], "image_digest": image_digest,
                "image_id": info["Id"], "config": config, "gpu_probe": gpu.stdout.strip()}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    subprocess.run([docker, *compose_args(), "config", "--quiet"], cwd=ROOT, check=True)
    print("Prepared read-only GGUF mount and pinned image. Next: run_20_llm_docker_start.py", flush=True)
    return docker


if __name__ == "__main__":
    prepare()
