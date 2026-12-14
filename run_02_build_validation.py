"""VS Code step 2: rebuild only the clean validation index, preserving its old copy."""
from project_workflow import run_stage

if __name__ == "__main__":
    run_stage("02_build_validation")
