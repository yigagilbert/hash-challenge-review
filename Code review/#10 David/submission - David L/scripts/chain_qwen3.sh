#!/bin/bash
# Chain: Qwen3-14B QLoRA stage 1 (honest val) — smoke -> train-only SFT -> val MBR-16.
set -uo pipefail
cd "$(dirname "$0")"
export HF_HUB_CACHE=/mnt/docker/hf_cache

echo "[chain_qwen3] smoke test start $(date)"
python train_qlora.py --model Qwen/Qwen3-14B --run-name qwen3_14b_smoke --smoke \
    --batch-size 2 --grad-accum 8 --max-seq-length 2048 \
    --train-file train_qwen_rag.jsonl --val-file val_qwen_rag.jsonl \
    || { echo "[chain_qwen3] SMOKE FAILED"; exit 1; }
rm -rf ../outputs/adapters/qwen3_14b_smoke

echo "[chain_qwen3] full training start $(date)"
python train_qlora.py --model Qwen/Qwen3-14B --run-name qwen3_14b_qlora_rag \
    --epochs 2 --batch-size 2 --grad-accum 8 --max-seq-length 2048 \
    --train-file train_qwen_rag.jsonl --val-file val_qwen_rag.jsonl --eval-rows 256 \
    || { echo "[chain_qwen3] TRAINING FAILED"; exit 1; }

echo "[chain_qwen3] val MBR-16 inference start $(date)"
MKL_THREADING_LAYER=GNU python exp_mbr_decode.py \
    --model Qwen/Qwen3-14B \
    --lora ../outputs/adapters/qwen3_14b_qlora_rag/final \
    --subsets Aka_Gha Eng_Gha Eng_Eth \
    --split val --n-samples 16 --quant \
    --tag qwen3_14b_val_n16 \
    || { echo "[chain_qwen3] VAL INFERENCE FAILED"; exit 1; }
echo "[chain_qwen3] DONE $(date) — compare vs 14B: Aka 0.3403 / Eng_Gha 0.4108 / Eng_Eth 0.7003"
