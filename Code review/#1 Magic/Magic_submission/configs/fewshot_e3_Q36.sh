#!/bin/bash
# Reference script — original Q3.6-27B K=3 RecA single-cand inference.
# Equivalent to the Q3.6 K=3 line inside scripts/launch_all_predicts.sh.
ROOT=/mnt/msrh/Magic_submission
mkdir -p $ROOT/training_logs
exec > >(stdbuf -oL tee -a $ROOT/training_logs/fewshot_e3_Q36_chain.log) 2>&1
echo "[$(date +%H:%M:%S)] Q36 on GPU 1 start"
conda activate vllm
OUT_DIR="$ROOT/_predict_workdir/Qwen3.6-27B-3fewshots-bs64-3eps-ckpt-1600"
OUT_JSONL="$OUT_DIR/final_predictions.jsonl"
OUT_CSV="$ROOT/candidate_csvs/Qwen3.6-27B-3fewshots-bs64-3eps-ckpt-1600.csv"
mkdir -p "$OUT_DIR" "$ROOT/candidate_csvs"
CUDA_VISIBLE_DEVICES=1 python \
  $ROOT/scripts/vllm_predict_extra.py \
  --base   $ROOT/hub/Qwen3.6-27B \
  --adapter $ROOT/checkpoints/Qwen3.6-27B-3fewshots-bs64-3eps-ckpt-1600 \
  --rag_test $ROOT/LF/data/msrh_rag_test_k3_AfriE5_TV.json \
  --out_jsonl "$OUT_JSONL" \
  --max_lora_rank 128 --max_new 512 \
  --max_model_len 6144 --mem_util 0.88 --max_num_seqs 32 \
  --temperature 0.0 --top_p 1.0 --best_of 1 --no_think \
  > $ROOT/training_logs/fewshot_Q36_predict.log 2>&1
python3 $ROOT/scripts/jsonl_rowidx_to_csv.py --jsonl "$OUT_JSONL" --out_csv "$OUT_CSV"
echo "[$(date +%H:%M:%S)] Q36 DONE"
