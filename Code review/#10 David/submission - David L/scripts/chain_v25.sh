#!/bin/bash
# v25 pipeline: retrain Qwen3 / Gemma / Mistral on TRAIN+VAL, regenerate their
# test samples, rebuild the all-train+val 4-way pool. Qwen2.5-14B is already
# train+val (mbr_samples_14b_final_test_n32). Serial on the single GPU; aborts
# on any step failure.
set -uo pipefail
cd "$(dirname "$0")"
export HF_HUB_CACHE=/mnt/docker/hf_cache MKL_THREADING_LAYER=GNU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=../outputs
TR="--epochs 2 --batch-size 2 --grad-accum 8 --lora-r 32 --max-seq-length 2048 --seed 42"
GS="--subsets Aka_Gha Eng_Gha Eng_Eth --split test --pool trainval --n-samples 16 --quant"
ok(){ echo "[chain_v25 $(date +%H:%M)] $1"; }
fail(){ echo "[chain_v25] !!! FAILED: $1"; exit 1; }

# 0. Mistral train+val SFT data (merge system->user on the final data)
python -c "from build_mistral_sft import merge; from pathlib import Path; S=Path('../outputs/sft_data'); merge(S/'train_qwen_rag_final.jsonl', S/'train_qwen_rag_final_mistral.jsonl')" > $L/log_v25_step0.txt 2>&1 || fail "mistral-data"
ok "step0 mistral train+val data done"

# 1. Gemma train+val
python train_qlora.py --model unsloth/gemma-3-12b-it --run-name gemma3_12b_qlora_rag_final \
  --train-file train_qwen_rag_final.jsonl --val-file val_qwen_rag.jsonl $TR > $L/log_v25_gemma_train.txt 2>&1 || fail "gemma-train"
ok "gemma trained"
python exp_mbr_decode.py --model unsloth/gemma-3-12b-it \
  --lora ../outputs/adapters/gemma3_12b_qlora_rag_final/final $GS --tag gemma_tv_test_n16 > $L/log_v25_gemma_gen.txt 2>&1 || fail "gemma-gen"
ok "gemma test samples done"

# 2. Mistral train+val
python train_qlora.py --model unsloth/Mistral-Nemo-Instruct-2407 --run-name mistral_nemo_qlora_rag_final \
  --train-file train_qwen_rag_final_mistral.jsonl --val-file val_qwen_rag_mistral.jsonl $TR > $L/log_v25_mistral_train.txt 2>&1 || fail "mistral-train"
ok "mistral trained"
python exp_mbr_decode.py --model unsloth/Mistral-Nemo-Instruct-2407 \
  --lora ../outputs/adapters/mistral_nemo_qlora_rag_final/final $GS --tag mistral_tv_test_n16 > $L/log_v25_mistral_gen.txt 2>&1 || fail "mistral-gen"
ok "mistral test samples done"

# 3. Qwen3 train+val (longest)
python train_qlora.py --model Qwen/Qwen3-14B --run-name qwen3_14b_qlora_rag_final \
  --train-file train_qwen_rag_final.jsonl --val-file val_qwen_rag.jsonl $TR > $L/log_v25_qwen3_train.txt 2>&1 || fail "qwen3-train"
ok "qwen3 trained"
python exp_mbr_decode.py --model Qwen/Qwen3-14B \
  --lora ../outputs/adapters/qwen3_14b_qlora_rag_final/final $GS --tag qwen3_tv_test_n16 > $L/log_v25_qwen3_gen.txt 2>&1 || fail "qwen3-gen"
ok "qwen3 test samples done"

# 4. build v25 (all-train+val 4-way pool + judge)
python build_v25.py > $L/log_v25_build.txt 2>&1 || fail "build-rouge"
python build_v25_judgecol.py > $L/log_v25_judgecol.txt 2>&1 || fail "build-judge"
ok "DONE -> submission_v25_judgecol.csv"
