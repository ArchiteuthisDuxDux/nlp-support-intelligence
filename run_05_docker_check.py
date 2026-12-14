"""Stage 1 / step A: launch with VS Code. Does not install or delete anything."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def docker_command():
    executable = shutil.which("docker")
    if not executable:
        candidate = Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe")
        executable = str(candidate) if candidate.is_file() else None
    if not executable:
        raise RuntimeError("Docker CLI not found. Install Docker Desktop with the WSL 2 backend, start it, then rerun this file.")
    return executable


def preflight():
    docker = docker_command()
    for args in (["info", "--format", "{{.OSType}}"], ["compose", "version"]):
        result = subprocess.run([docker, *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "Docker Engine is unavailable. Start Docker Desktop.")
        if args[0] == "info" and result.stdout.strip() != "linux":
            raise RuntimeError("Switch Docker Desktop to Linux containers.")
        print(result.stdout.strip())
    subprocess.run([docker, "compose", "config", "--quiet"], cwd=ROOT, check=True, timeout=30)
    print("Docker and Compose configuration: OK")
    return docker


if __name__ == "__main__":
    try:
        preflight()
    except (RuntimeError, subprocess.SubprocessError) as error:
        print("BLOCKED:", error)
        sys.exit(1)
