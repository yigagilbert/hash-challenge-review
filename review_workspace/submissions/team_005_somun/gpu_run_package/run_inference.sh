#!/usr/bin/env bash
set -euo pipefail

SUBMISSION_DIR="${SUBMISSION_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun}"
OFFICIAL_DIR="${OFFICIAL_DIR:-/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns}"
RUN_DIR="${RUN_DIR:-review_workspace/submissions/team_005_somun/reviewer_run}"
OUTPUT_DIR="${OUTPUT_DIR:-review_workspace/submissions/team_005_somun/outputs}"
LOG_DIR="${LOG_DIR:-review_workspace/submissions/team_005_somun/logs}"
mkdir -p "$RUN_DIR" "$OUTPUT_DIR" "$LOG_DIR"
cd "$SUBMISSION_DIR"

echo "[environment] $(date -u)" | tee "$LOG_DIR/environment_setup.log"
python --version 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
nvidia-smi 2>&1 | tee -a "$LOG_DIR/environment_setup.log" || true

# Environment setup inferred from submitted files.
python -m venv .venv 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
source .venv/bin/activate 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
python -m pip install --upgrade pip 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
python -m pip install -r 'requirements-train - Ngọc Phạm.txt' 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
python -m pip install -r submission_0.72/requirements-agg.txt 2>&1 | tee -a "$LOG_DIR/environment_setup.log"
python -m pip install -r submission_0.72/requirements-serve.txt 2>&1 | tee -a "$LOG_DIR/environment_setup.log"

# Inference commands inferred from static scan.
run_step() {
  echo "+ $*" | tee -a "$LOG_DIR/inference_command.txt"
  bash -lc "$*" 2>&1 | tee -a "$LOG_DIR/inference.log"
}

run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python generate_rag_datasets.py --train-csv data/Train.csv --test-csv data/Test.csv --val-csv data/Val.csv --n-shots 5 --out-dir out'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_14b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_14b_k5'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_32b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_32b_k5'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen35_27b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen35_27b_k5'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_14b_k5.yaml --adapters-root out/adapters/qwen3_14b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_32b_k5.yaml --adapters-root out/adapters/qwen3_32b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds'
run_step 'cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen35_27b_k5.yaml --adapters-root out/adapters/qwen35_27b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds'
run_step 'cd submission_0.72 && python vote_exps.py --preds out/preds/*.csv --out submission.csv'

echo "[done] inspect $OUTPUT_DIR and submission folder for generated CSVs" | tee -a "$LOG_DIR/inference.log"
