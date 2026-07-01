#!/bin/bash
# Launch all 19 inference runs to produce descriptive-named CSVs in candidate_csvs/
#
# Usage:  bash /mnt/msrh/Magic_submission/scripts/launch_all_predicts.sh
#
# Assumes the synchronized workspace at /mnt/msrh/Magic_submission/ holds:
#   - 19 LoRA adapters in /mnt/msrh/Magic_submission/checkpoints/<descriptive_name>/
#   - Qwen base models in /mnt/msrh/Magic_submission/hub/{Qwen3.5-27B,Qwen3.6-27B,Qwen3-32B}/
#   - vLLM env activated (`conda activate vllm`)
#   - 8× H100 80GB available (script fans out 8-at-a-time across GPUs 0..7)
#   - Test data prepared (run data_builders/build_fewshot_test*.py first):
#       LF/data/msrh_rag_test_k3_AfriE5_TV.json                    (K=3 base — NoFewshots only)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json         (K=3 fewshot)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k4.json         (K=4 fewshot)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json         (K=5 fewshot)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k5_v8.json      (K=5 v8 — via build_v8_k5_fewshot.py)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json         (K=7 fewshot)
#       LF/data/msrh_rag_test_k3_AfriE5_TV_fewshot_k7_v8.json      (K=7 v8 — via build_v8_k7_fewshot.py)
#
# Outputs:  /mnt/msrh/Magic_submission/candidate_csvs/<descriptive_name>.csv  (19 files, ready for ensemble)
#
# NOTE: max_model_len + max_num_seqs are set per-cand to MATCH the original H100
# inference runs that produced the winning go.csv (byte-identical reproduction).
# Different (max_model_len, max_num_seqs) → different KV-cache layout → tiny
# numerical drift in paged-attention even at T=0 greedy → diverging tokens.
#
set -e
ROOT=/mnt/msrh/Magic_submission
CKPT_ROOT=$ROOT/checkpoints     # ⭐ Provided LoRA adapters (1:1 with output CSV names)
HUB_ROOT=$ROOT/hub              # Qwen3.5-27B, Qwen3.6-27B, Qwen3-32B base models
TEST_DIR=$ROOT/LF/data          # JSONL test files (output of data_builders/)
OUT_DIR=$ROOT/candidate_csvs    # final CSVs go here
LOG_DIR=$ROOT/training_logs/predict
mkdir -p $OUT_DIR $LOG_DIR

# ─────────────────────────────────────────────────────────────────────
# Predict helper: 1 GPU per adapter, 2618 prompts, deterministic decode
# Convention: ADAPTER folder name == output CSV basename (without .csv)
# Runs in the BACKGROUND so callers can fan out 8 at a time across GPUs 0..7.
# ─────────────────────────────────────────────────────────────────────
predict_one () {
  local NAME="$1"           # descriptive name (without .csv) — also the checkpoints/ subfolder name
  local BASE="$2"           # base model path
  local TEST_JSON="$3"      # test JSONL (with fewshot demos pre-formatted)
  local MAX_LEN="$4"        # max_model_len — must match original to byte-reproduce
  local MAX_SEQS="$5"       # max_num_seqs — must match original to byte-reproduce
  local GPU="$6"            # GPU index 0..7
  local ADAPTER=$CKPT_ROOT/$NAME
  local WORK=$ROOT/_predict_workdir/$NAME
  mkdir -p $WORK

  if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
    echo "  ✗ MISSING adapter: $ADAPTER (skipping)"
    return
  fi
  if [ ! -f "$TEST_JSON" ]; then
    echo "  ✗ MISSING test JSON: $TEST_JSON (skipping $NAME)"
    return
  fi

  echo "  → [GPU $GPU] launching $NAME (max_len=$MAX_LEN max_seqs=$MAX_SEQS)"
  (
    CUDA_VISIBLE_DEVICES=$GPU python $ROOT/scripts/vllm_predict_extra.py \
      --base "$BASE" --adapter "$ADAPTER" \
      --rag_test "$TEST_JSON" --out_jsonl "$WORK/predictions.jsonl" \
      --max_lora_rank 128 --max_new 512 \
      --max_model_len $MAX_LEN --mem_util 0.88 --max_num_seqs $MAX_SEQS \
      --temperature 0.0 --top_p 1.0 --best_of 1 --no_think \
      > "$LOG_DIR/$NAME.log" 2>&1 \
    && python $ROOT/scripts/jsonl_rowidx_to_csv.py \
      --jsonl "$WORK/predictions.jsonl" \
      --out_csv "$OUT_DIR/$NAME.csv" \
      >> "$LOG_DIR/$NAME.log" 2>&1 \
    && echo "  ✓ $NAME.csv" \
    || echo "  ✗ $NAME FAILED (see $LOG_DIR/$NAME.log)"
  ) &
}

# Wait for the current 8-up batch to finish before starting the next.
batch_wait () { wait; }

# ============================================================
# Per-cand (max_model_len, max_num_seqs) sourced from the original
# H100 chain scripts that produced go.csv (LB 0.738783):
#
#   Q3.5/Q3.6 K=3 v1     6144 / 64   (fewshot_3ep_27b_chain.sh)
#   Q3.6  K=3 v1 (RecA)  6144 / 32   (fewshot_e3_Q36.sh — uses 32)
#   Q3.5/Q3.6 K=4 v1     6144 / 64   (q35_4b_k4_3ep_chain.sh, q36_27b_k4_3ep_chain.sh)
#   Q3.5  K=5 v8         7168 / 64   (q35_27b_k5_v8 chain — extrapolated from K=5 family)
#   Q3.6  K=5 v1         7168 / 64   (q36_27b_k5_chain_v2.sh)
#   Q3.5/Q3-32B K=7 v1   9216 / 32   (q35_k7_chain.sh, aae_k7_chain.sh)
#   Q3.6  K=7 v8        10240 / 32   (aae32b_k7v8_chain.sh — same K=7 v8 pattern)
#   Q3-32B K=3 v1        6144 / 64   (aae32b_predict_chain.sh)
#   Q3-32B K=5 v1        7168 / 64   (aae_k5_chain.sh)
#   3 NoFewshots         6144 / 32   (fewshot_e3_bs64_2800.sh, fewshot_e3_Q36.sh, fewshot_e3_AAE32B.sh)
#
# Changing ANY of these affects vLLM paged-attention block allocation and can
# produce different greedy tokens. Match exactly to byte-reproduce.
# ============================================================

# ============================================================
# BATCH 1 (GPUs 0..7): 7 Qwen3.5-27B fewshot cands + 1 mediator
# ============================================================
echo "=== Batch 1 — Qwen3.5-27B fewshot pool ==="
predict_one "Qwen3.5-27B-3fewshots-bs64-3eps-ckpt-1200"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json"     6144  64  0
predict_one "Qwen3.5-27B-3fewshots-bs64-3eps-ckpt-1100"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json"     6144  64  1
predict_one "Qwen3.5-27B-3fewshots-bs64-5eps-ckpt-1200"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json"     6144  64  2
predict_one "Qwen3.5-27B-4fewshots-bs64-3eps-ckpt-1600"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k4.json"     6144  64  3
# ⭐ KEY: v8 anchored-extraction prompt (NEW BEST SINGLE LB 0.72325)
predict_one "Qwen3.5-27B-5fewshots-bs64-3eps-v8prompt-ckpt-1500"    "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5_v8.json"  7168  64  4
predict_one "Qwen3.5-27B-7fewshots-bs64-3eps-ckpt-1600"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json"     9216  32  5
# ⭐ Early-tap (anti-overfit): same training, earlier ckpt
predict_one "Qwen3.5-27B-7fewshots-bs64-3eps-ckpt-1200"             "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json"     9216  32  6
predict_one "Qwen3.5-27B-NoFewshots-bs64-5eps-ckpt-2800"            "$HUB_ROOT/Qwen3.5-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV.json"                6144  32  7
batch_wait
echo "  ✓ Batch 1 done"
echo

# ============================================================
# BATCH 2 (GPUs 0..7): Qwen3.6-27B pool + Qwen3-32B K=3 + 2 mediators
# ============================================================
echo "=== Batch 2 — Qwen3.6-27B pool + Qwen3-32B K=3 + mediators ==="
predict_one "Qwen3.6-27B-3fewshots-bs64-3eps-ckpt-1600"             "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json"     6144  32  0
predict_one "Qwen3.6-27B-4fewshots-bs64-3eps-ckpt-1400"             "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k4.json"     6144  64  1
predict_one "Qwen3.6-27B-5fewshots-bs64-3eps-ckpt-1200"             "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json"     7168  64  2
# ⭐ Early-tap (anti-overfit)
predict_one "Qwen3.6-27B-5fewshots-bs64-3eps-ckpt-1000"             "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json"     7168  64  3
predict_one "Qwen3.6-27B-7fewshots-bs64-3eps-ckpt-1600"             "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7_v8.json" 10240  32  4
predict_one "Qwen3.6-27B-NoFewshots-bs64-5eps-ckpt-2600"            "$HUB_ROOT/Qwen3.6-27B" "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV.json"                6144  32  5
predict_one "Qwen3-32B-3fewshots-bs64-3eps-ckpt-1400"               "$HUB_ROOT/Qwen3-32B"   "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json"     6144  64  6
predict_one "Qwen3-32B-NoFewshots-bs64-4eps-ckpt-6500"              "$HUB_ROOT/Qwen3-32B"   "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV.json"                6144  32  7
batch_wait
echo "  ✓ Batch 2 done"
echo

# ============================================================
# BATCH 3 (GPUs 0..2): remaining Qwen3-32B K=5/K=7 cands (3 left)
# ============================================================
echo "=== Batch 3 — Qwen3-32B K=5/K=7 ==="
predict_one "Qwen3-32B-5fewshots-bs64-3eps-ckpt-1700"               "$HUB_ROOT/Qwen3-32B"   "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json"     7168  64  0
predict_one "Qwen3-32B-7fewshots-bs64-3eps-ckpt-1600"               "$HUB_ROOT/Qwen3-32B"   "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json"     9216  32  1
# ⭐ Early-tap (anti-overfit)
predict_one "Qwen3-32B-7fewshots-bs64-3eps-ckpt-1200"               "$HUB_ROOT/Qwen3-32B"   "$TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json"     9216  32  2
batch_wait
echo "  ✓ Batch 3 done"

echo
echo "=== All 19 predictions complete ==="
ls -lh $OUT_DIR/ | tail -20
echo
echo "Next step:  python $ROOT/scripts/build_ensemble.py"
