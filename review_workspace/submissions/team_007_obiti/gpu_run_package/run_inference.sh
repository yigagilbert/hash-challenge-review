#!/usr/bin/env bash
set -euo pipefail

SUBMISSION_DIR="${SUBMISSION_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#7 Obiti}"
OFFICIAL_DIR="${OFFICIAL_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns}"
RUN_DIR="${RUN_DIR:-review_workspace/submissions/team_007_obiti/reviewer_run}"
OUTPUT_DIR="${OUTPUT_DIR:-review_workspace/submissions/team_007_obiti/outputs}"
LOG_DIR="${LOG_DIR:-review_workspace/submissions/team_007_obiti/logs}"
mkdir -p "$RUN_DIR" "$OUTPUT_DIR" "$LOG_DIR"
cd "$SUBMISSION_DIR"

echo "[environment] $(date -u)" | tee "$LOG_DIR/environment_setup.log"
python --version 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
nvidia-smi 2>&1 | tee -a "$LOG_DIR/environment_setup.log" || true

# Environment setup inferred from submitted files.
python -m venv .venv 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
source .venv/bin/activate 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
python -m pip install --upgrade pip 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
# No requirements/environment file detected. Install dependencies from README manually. 2>&1 | tee -a "$LOG_DIR/environment_setup.log"

# Inference commands inferred from static scan.
run_step() {
  echo "+ $*" | tee -a "$LOG_DIR/inference_command.txt"
  bash -lc "$*" 2>&1 | tee -a "$LOG_DIR/inference.log"
}

run_step 'jupyter nbconvert --to notebook --execute pipeline.ipynb --output executed_pipeline.ipynb'

echo "[done] inspect $OUTPUT_DIR and submission folder for generated CSVs" | tee -a "$LOG_DIR/inference.log"
