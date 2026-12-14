"""Start the full Docker stack and open the operator workspace."""
import subprocess
import sys
import webbrowser
from run_05_docker_check import ROOT

if __name__ == "__main__":
    subprocess.run([sys.executable, "-B", str(ROOT / "run_20_llm_docker_start.py")], cwd=ROOT, check=True)
    webbrowser.open("http://127.0.0.1:8000/")
    print("Operator workspace: http://127.0.0.1:8000/")
    print("Next: run_23_ui_verify.py (optional smoke check). Stop both containers with run_08_docker_stop.py.")
