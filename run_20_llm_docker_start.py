"""Start the full local stack: ensemble, retrieval, RAG and CUDA llama.cpp."""
import subprocess
from run_05_docker_check import ROOT
from run_19_llm_docker_prepare import prepare, compose_args

if __name__ == "__main__":
    if not (ROOT / ".artifacts/knowledge_base/manifest.json").is_file():
        raise RuntimeError("Knowledge index missing; run run_12_kb_build.py")
    docker = prepare()
    subprocess.run([docker, *compose_args(), "up", "--build", "--detach", "--wait",
                    "--wait-timeout", "300"], cwd=ROOT, check=True)
    print("Next: run_21_llm_docker_verify.py. Swagger: http://127.0.0.1:8000/docs")
