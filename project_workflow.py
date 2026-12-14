"""Four VS Code entry points; use the selected study interpreter, never a shell."""
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from runtime_config import configure_runtime


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run(script, arguments, directory):
    command = [sys.executable, "-B", "-u", str(ROOT / script), *map(str, arguments)]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with (directory / "console.log").open("a", encoding="utf-8") as log:
        log.write("\nRUN " + repr(command) + "\n")
        with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            result = process.wait()
    if result:
        raise RuntimeError(f"{script} failed (exit {result}). Full output: {directory / 'console.log'}")


def cached_model_info(model_id):
    from huggingface_hub import try_to_load_from_cache
    local = Path(model_id)
    if local.is_dir():
        snapshot = local.resolve()
    else:
        config = try_to_load_from_cache(model_id, "config.json")
        if not isinstance(config, str):
            raise FileNotFoundError(f"Model is not in the local cache: {model_id}")
        snapshot = Path(config).parent
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        weights = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    elif (snapshot / "model.safetensors").exists():
        weights = ["model.safetensors"]
    elif (snapshot / "pytorch_model.bin").exists():
        weights = ["pytorch_model.bin"]
    else:
        raise FileNotFoundError(f"No cached model weights: {snapshot}")
    for name in ["config.json", "tokenizer_config.json", *weights]:
        path = snapshot / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty cached file: {path}")
    return {"model_id": model_id, "snapshot": str(snapshot), "weights": weights,
            "weight_bytes": sum((snapshot / name).stat().st_size for name in weights)}


def _check(settings, directory):
    from pipeline_utils import load_label_names
    names = ("torch", "transformers", "datasets", "numpy", "pandas", "scikit-learn",
             "catboost", "sentence-transformers", "accelerate")
    if settings["llm_load_in_4bit"]:
        names += ("bitsandbytes",)
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(
                f"Missing {name} in {sys.executable}. Select D:/Dev/envs/study/python.exe in VS Code."
            ) from None
    import torch
    if settings["llm_load_in_4bit"] and not torch.cuda.is_available():
        raise RuntimeError("The configured 4-bit workflow requires CUDA in the selected interpreter.")
    caches = [cached_model_info(settings["llm_model_name"]),
              cached_model_info("sentence-transformers/all-MiniLM-L6-v2")]
    report = {"python": sys.executable, "versions": versions, "cache": caches,
              "labels": len(load_label_names()), "cuda": torch.cuda.is_available(),
              "offline_only": settings["offline_only"]}
    _write(directory / "environment.json", report)
    for model in caches:
        print("CACHE OK:", model["model_id"], model["weight_bytes"], "bytes", flush=True)
    # unittest.main exits with the appropriate status; no model downloads in tests.
    _run("run_tests.py", [], directory)
    _run("src/predict_intent.py", [], directory)


def _build(directory):
    from pipeline_utils import index_paths, load_banking77, validation_split_indices, verify_validation_index
    previous = directory / "previous_validation_index"
    for path in index_paths("validation").values():
        if path.exists():
            previous.mkdir(exist_ok=True)
            shutil.copy2(path, previous / path.name)
    _run("src/build_kb_prototypes.py", ["--split", "validation"], directory)
    _run("src/build_prototype_documents.py", ["--split", "validation"], directory)
    train = load_banking77("train")
    fit, heldout = validation_split_indices(train["label"])
    verify_validation_index(list(train["text"]), list(train["label"]), fit, heldout)
    print("VALIDATION INDEX OK:", len(fit), "training rows;", len(heldout), "held-out rows", flush=True)


def _smoke(directory):
    from llm_intent_resolver import resolve_intent_with_llm
    queries = ["Can i get payed through this system?",
               "Why is my card payment being declined?",
               "What is the weather tomorrow?"]
    rows = []
    for query in queries:
        result = resolve_intent_with_llm(query, retrieval_scope="validation")
        rows.append({"query": query, **result})
        _write(directory / "llm_smoke.json", rows)
        print("LLM:", query, "->", result["intent"], "status:", result["status"], flush=True)
        if not result["valid"]:
            raise RuntimeError(f"{result['error_code']}: {result['reason']}")
    print("LLM SMOKE OK: 3 valid structured outputs. This is not an accuracy benchmark.", flush=True)


def _compare(settings, directory):
    summary, selected_indices = {}, None
    for mode in settings["candidate_modes"]:
        _run("src/evaluate_llm_fallback_val.py", [
            "--candidate-mode", mode, "--max-samples", settings["max_llm_samples"],
            "--seed", settings["sample_seed"], "--output-dir", directory,
        ], directory)
        reports = list(directory.glob(f"llm_fallback_{mode}_*.json"))
        if len(reports) != 1:
            raise RuntimeError(f"Expected exactly one fresh report for {mode}.")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        if not report.get("complete") or report["summary"]["resolver_errors"]:
            raise RuntimeError(f"Incomplete or failed run: {reports[0]}")
        indices = [row["dataset_index"] for row in report["samples"]]
        if selected_indices is not None and indices != selected_indices:
            raise RuntimeError("Candidate modes were evaluated on different examples.")
        selected_indices = indices
        summary[mode] = {"report": reports[0].name, **report["summary"]}
    _write(directory / "summary.json", summary)
    lines = ["BANKING77: fresh validation comparison", f"Output: {directory}", ""]
    for mode, result in summary.items():
        lines.append(
            f"{mode}: n={result['samples']}, ensemble={result['ensemble_accuracy']:.2%}, "
            f"LLM={result['llm_accuracy']:.2%}, corrected={result['corrected']}, "
            f"spoiled={result['spoiled']}, resolver_errors={result['resolver_errors']}"
        )
    (directory / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run_stage(stage):
    # Windows consoles can default to cp1251; model progress bars contain Unicode.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    settings = configure_runtime()
    if stage not in ("01_check", "02_build_validation", "03_test_llm", "04_compare_llm"):
        raise ValueError(f"Unknown stage: {stage}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "reports" / "runs" / f"{stage}_{stamp}_{uuid4().hex[:6]}"
    directory.mkdir(parents=True)
    status = {"stage": stage, "python": sys.executable, "settings": settings, "complete": False}
    _write(directory / "status.json", status)
    print("START:", stage, "\nPython:", sys.executable, "\nReports:", directory, flush=True)
    try:
        if stage == "01_check":
            _check(settings, directory)
        elif stage == "02_build_validation":
            _build(directory)
        elif stage == "03_test_llm":
            _smoke(directory)
        else:
            _compare(settings, directory)
    except Exception as error:
        _write(directory / "status.json", {**status, "failed": True, "error": str(error)})
        traceback.print_exc()
        print("FAILED:", error, "\nDiagnostics:", directory, flush=True)
        raise SystemExit(1) from error
    _write(directory / "status.json", {**status, "complete": True})
    _write(ROOT / "reports" / "last_workflow_run.json", {"stage": stage, "directory": str(directory)})
    print("DONE:", stage, "\nReports:", directory, flush=True)
