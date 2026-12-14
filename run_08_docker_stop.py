"""Stop this project's containers; preserve volumes, weights and all caches."""
import subprocess
from run_05_docker_check import ROOT, docker_command

if __name__ == "__main__":
    subprocess.run([docker_command(), "compose", "down", "--remove-orphans"], cwd=ROOT, check=True)
