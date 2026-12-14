"""Load only an existing GGUF in LM Studio; no model downloads or installations."""
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "mistral-nemo-instruct-12b-imat"
IDENTIFIER = "support-mistral"


def start():
    lms = shutil.which("lms") or str(Path.home() / ".lmstudio/bin/lms.exe")
    if not Path(lms).is_file():
        raise RuntimeError("LM Studio CLI not found. Open LM Studio and enable its CLI integration.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:1234/v1/models", timeout=10) as response:
            models = json.load(response)
    except urllib.error.HTTPError:
        raise RuntimeError("Port 1234 responds with an HTTP error; inspect LM Studio settings.")
    except urllib.error.URLError:
        # Do not restart a working server: that interrupts in-flight generations.
        subprocess.run([lms, "server", "start", "--port", "1234", "--bind", "127.0.0.1"], check=True, timeout=30)
        with opener.open("http://127.0.0.1:1234/v1/models", timeout=10) as response:
            models = json.load(response)
    # Idempotent: keep an existing instance with our explicit identifier.
    if not any(row["id"] == IDENTIFIER for row in models["data"]):
        subprocess.run([lms, "load", MODEL, "--identifier", IDENTIFIER, "--context-length", "4096",
                        "--gpu", "0.7", "--parallel", "1", "--yes"], check=True, timeout=300)
        with opener.open("http://127.0.0.1:1234/v1/models", timeout=10) as response:
            models = json.load(response)
    if not any(row["id"] == IDENTIFIER for row in models["data"]):
        raise RuntimeError("Expected support-mistral is not served; inspect LM Studio Developer tab")
    print("Local LLM is served. Keep LM Studio running. Next: run_16_rag_start.py")
    print("Provider is bound to loopback; Docker reachability is checked by script 17.")


if __name__ == "__main__":
    start()
