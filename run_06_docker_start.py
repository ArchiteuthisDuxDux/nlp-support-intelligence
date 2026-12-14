"""Stage 1 / step B: build and start only this project's API container."""
import subprocess
from run_05_docker_check import ROOT, preflight

if __name__ == "__main__":
    docker = preflight()
    subprocess.run([docker, "compose", "up", "--build", "--detach", "--wait", "--wait-timeout", "120"],
                   cwd=ROOT, check=True)
    print("API: http://127.0.0.1:8000/docs")
    print("Next: run_07_docker_verify.py. Readiness is intentionally 503 until stage 2.")
