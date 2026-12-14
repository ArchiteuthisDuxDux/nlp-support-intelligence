"""Prove GPU runtime, immutable mount, RAG, and provider failure/recovery."""
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from run_05_docker_check import ROOT, docker_command
from run_07_docker_verify import request
from run_17_rag_verify import verify as verify_rag
from run_19_llm_docker_prepare import MANIFEST, compose_args, sha256


def verify():
    docker = docker_command()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    def compose(*args):
        return subprocess.check_output([docker, *compose_args(), *args], cwd=ROOT, text=True).strip()
    def inspect(service):
        return json.loads(subprocess.check_output([docker, "inspect", compose("ps", "--quiet", service)], text=True))[0]
    llm, api = inspect("llm"), inspect("api")
    assert llm["State"]["Health"]["Status"] == "healthy"
    assert llm["Image"] == manifest["image_id"]
    mounts = [m for m in llm["Mounts"] if m["Destination"] == "/models/mistral.gguf"]
    assert len(mounts) == 1 and not mounts[0]["RW"] and mounts[0]["Type"] == "bind", mounts
    # Docker Desktop may represent the source as /run/desktop/mnt/host/c/...;
    # compare the content hash inside the container below, not path spelling.
    assert not any(llm["NetworkSettings"]["Ports"].values()), "LLM port must not be published"
    assert any("gpu" in caps for req in llm["HostConfig"]["DeviceRequests"] for caps in req["Capabilities"])
    assert "LLM_BASE_URL=http://llm:8080/v1" in api["Config"]["Env"]
    logs = compose("logs", "--no-color", "llm")
    offloaded = re.search(r"offloaded (\d+)/(\d+) layers to GPU", logs)
    assert offloaded and int(offloaded.group(1)) > 0, "No proof of model GPU offload in llama.cpp logs"
    assert int(offloaded.group(1)) == manifest["config"]["gpu_layers"], "GPU offload differs from prepared config"
    print("GPU offload:", offloaded.group(0), "; checking mounted GGUF SHA256...", flush=True)
    inside_hash = compose("exec", "-T", "llm", "sha256sum", "/models/mistral.gguf").split()[0]
    assert inside_hash == manifest["model_sha256"], "Mounted GGUF differs from prepared model"
    print("Mounted weights match. Running five real RAG requests...", flush=True)
    rag_report = verify_rag()
    # Regression checks remain independent of text generation.
    subprocess.run([sys.executable, "-B", "run_11_ml_verify.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", "run_14_kb_verify.py"], cwd=ROOT, check=True)
    failure = {}
    try:
        print("Stopping LLM to test failure isolation...", flush=True)
        compose("stop", "llm")
        status, health, _ = request("/health/ready")
        answer_status, answer, _ = request("/v1/answer", {"text": "The cash machine kept my card"})
        classify_status, classification, _ = request("/v1/classify", {"text": "Why was my card declined?"})
        assert status == 503 and not health["answer_ready"], health
        assert answer_status == 503 and answer["error"] == "llm_unavailable" and "suggested_reply" not in answer, answer
        assert classify_status == 200 and classification["intent"] == "declined_card_payment", classification
        failure = {"health_status": status, "answer_status": answer_status, "answer": answer,
                   "classifier_intent": classification["intent"]}
    finally:
        # Always restore the provider, even if a fault assertion failed.
        print("Restoring LLM; waiting for model readiness...", flush=True)
        compose("start", "llm")
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                status, restored, _ = request("/health/ready")
                if status == 200 and restored["answer_ready"]:
                    break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("LLM did not recover after restart; inspect Docker logs")
    assert sha256(manifest["model_path"]) == manifest["model_sha256"], "Host weights changed"
    folder = ROOT / "reports/docker_llm"
    folder.mkdir(exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    path.write_text(json.dumps({
        "passed": True, "image_digest": manifest["image_digest"], "model_sha256": inside_hash,
        "runtime_config": manifest["config"], "gpu_probe": manifest["gpu_probe"],
        "model_bytes": manifest["model_bytes"], "gpu_offloaded_layers": int(offloaded.group(1)),
        "total_layers": int(offloaded.group(2)), "read_only_model_mount": True,
        "llm_port_published": False, "rag_report": str(Path(rag_report).relative_to(ROOT)),
        "failure_check": failure, "recovered_health": restored,
        "limitation": "Development smoke checks only; semantic quality and production readiness not established.",
    }, indent=2) + "\n", encoding="utf-8")
    print("PASS: Docker GPU + mounted model hash + RAG + classifier/retrieval regression + provider failure/recovery.")
    print("Report:", path)
    print("Stop both services with run_08_docker_stop.py; LM Studio is not needed.")


if __name__ == "__main__":
    verify()
