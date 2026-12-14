"""Start Docker API with document retrieval and the local LM Studio provider."""
import subprocess
from run_05_docker_check import ROOT, preflight
from run_09_ml_prepare import prepare, compose_args

if __name__ == "__main__":
    if not (ROOT / ".artifacts/knowledge_base/manifest.json").exists():
        raise RuntimeError("Run run_12_kb_build.py first")
    prepare()
    docker = preflight()
    subprocess.run([docker, *compose_args(), "-f", "compose.retrieval.yaml", "-f", "compose.rag.yaml",
                    "up", "--build", "--detach", "--wait", "--wait-timeout", "300"], cwd=ROOT, check=True)
    print("Next: run_17_rag_verify.py. Swagger: http://127.0.0.1:8000/docs")
