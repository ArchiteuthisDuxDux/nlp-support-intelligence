"""Stage 2/B: build the CPU ML image and start it; leave Qwen/Mistral unloaded."""
import subprocess
from run_05_docker_check import ROOT, preflight
from run_09_ml_prepare import prepare, compose_args

if __name__ == "__main__":
    prepare()
    docker = preflight()
    subprocess.run([docker, *compose_args(), "up", "--build", "--detach", "--wait", "--wait-timeout", "300"],
                   cwd=ROOT, check=True)
    print("Run run_11_ml_verify.py. API: http://127.0.0.1:8000/docs")
