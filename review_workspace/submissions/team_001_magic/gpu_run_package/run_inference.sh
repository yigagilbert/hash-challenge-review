#!/usr/bin/env bash
set -euo pipefail

SUBMISSION_DIR="${SUBMISSION_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic}"
OFFICIAL_DIR="${OFFICIAL_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns}"
RUN_DIR="${RUN_DIR:-review_workspace/submissions/team_001_magic/reviewer_run}"
OUTPUT_DIR="${OUTPUT_DIR:-review_workspace/submissions/team_001_magic/outputs}"
LOG_DIR="${LOG_DIR:-review_workspace/submissions/team_001_magic/logs}"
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

run_step 'python Magic_submission/data_builders/build_afrie5_k5.py --k 3'
run_step 'python Magic_submission/data_builders/build_fewshot_test.py'
run_step 'python Magic_submission/data_builders/build_fewshot_test_k4.py'
run_step 'python Magic_submission/data_builders/build_fewshot_test_k5.py'
run_step 'python Magic_submission/data_builders/build_fewshot_test_k7.py'
run_step 'python Magic_submission/scripts/build_v8_k5_fewshot.py'
run_step 'python Magic_submission/scripts/build_v8_k7_fewshot.py'
run_step 'bash Magic_submission/scripts/launch_all_predicts.sh'
run_step 'python Magic_submission/scripts/build_ensemble.py'

echo "[done] inspect $OUTPUT_DIR and submission folder for generated CSVs" | tee -a "$LOG_DIR/inference.log"
