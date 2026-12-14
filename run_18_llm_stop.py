"""Stop the local provider separately from Docker; preserve cached weights."""
import shutil
import subprocess
from pathlib import Path

if __name__ == "__main__":
    lms = shutil.which("lms") or str(Path.home() / ".lmstudio/bin/lms.exe")
    subprocess.run([lms, "unload", "support-mistral"], check=True, timeout=60)
    subprocess.run([lms, "server", "stop"], check=True, timeout=30)
    print("LM Studio provider stopped; model files preserved.")
