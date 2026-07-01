#!/usr/bin/env bash
set -euo pipefail

OFFICIAL_DIR="${OFFICIAL_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns}"
PREDICTION_FILE="${PREDICTION_FILE:-review_workspace/submissions/team_006_brainiac/outputs/generated_submission.csv}"
GOLD_FILE="${GOLD_FILE:-}"
REPORT_DIR="${REPORT_DIR:-review_workspace/submissions/team_006_brainiac/reports}"
LOG_DIR="${LOG_DIR:-review_workspace/submissions/team_006_brainiac/logs}"
mkdir -p "$REPORT_DIR" "$LOG_DIR"

if [[ ! -f "$PREDICTION_FILE" ]]; then
  echo "Prediction file not found: $PREDICTION_FILE" | tee "$LOG_DIR/evaluation.log"
  exit 2
fi
if [[ -z "$GOLD_FILE" ]]; then
  echo "GOLD_FILE is required for score reproduction. Set it to the official reference CSV." | tee "$LOG_DIR/evaluation.log"
  exit 2
fi

python /Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/review_workspace/scripts/run_official_evaluation_wrapper.py --pred "$PREDICTION_FILE" --gold "$GOLD_FILE" --official "$OFFICIAL_DIR" --out "$REPORT_DIR" 2>&1 | tee "$LOG_DIR/evaluation.log"
