#!/usr/bin/env bash
# =============================================================================
# reproduce.sh — end-to-end driver: raw CSVs -> WINNING SUBMISSION.
#   submission_v23_judgecol.csv  (public LB 0.697241, private LB 0.694836 = private best)
#
# The pipeline is staged. Each stage writes durable artifacts (SFT data, LoRA
# adapters, MBR sample CSVs, intermediate submissions) that the next stage reads,
# so a stage can be re-run independently. The committed submissions/*.csv act as
# checkpoints: you can START from any stage if its inputs already exist.
#
# Hardware: 1x NVIDIA RTX 5090 (32 GB). Serial — the full run is ~38 h of GPU time
# (4 QLoRA fine-tunes + MBR decoding + judge passes + selection arm).
#
# Usage:
#   bash reproduce.sh              # run all stages A..E in order
#   START_AT=C bash reproduce.sh   # skip to generation (ETL + selection base already built)
#   STOP_AFTER=C bash reproduce.sh # stop after a stage
#   DRY_RUN=1 bash reproduce.sh    # print the commands without executing
# Stage letters: A=ETL  B=selection-base  C=generation  D=assemble  E=verify
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/scripts"

# --- environment (Section 3 of DOCUMENTATION.md) ----------------------------
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/docker/hf_cache}   # big bases live here (home disk is small)
export MKL_THREADING_LAYER=GNU                              # else vLLM crashes under conda/MKL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # avoids OOM fragmentation
export TOKENIZERS_PARALLELISM=false
SEED=42
L=../outputs; mkdir -p "$L/sft_data" "$L/emb_cache" ../submissions

START_AT=${START_AT:-A}; STOP_AFTER=${STOP_AFTER:-E}; DRY_RUN=${DRY_RUN:-0}
order(){ case $1 in A)echo 0;;B)echo 1;;C)echo 2;;D)echo 3;;E)echo 4;;esac; }
active(){ [ "$(order "$1")" -ge "$(order "$START_AT")" ] && [ "$(order "$1")" -le "$(order "$STOP_AFTER")" ]; }
run(){ echo "+ $*"; [ "$DRY_RUN" = 1 ] || eval "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
banner(){ echo; echo "############ STAGE $1 — $2 ############"; }

# Common QLoRA hyperparameters (seed-fixed) and the gen-subset decode flags.
TR="--epochs 2 --batch-size 2 --grad-accum 8 --lora-r 32 --max-seq-length 2048 --seed $SEED"
GS="--subsets Aka_Gha Eng_Gha Eng_Eth --split test --pool trainval --quant --seed $SEED"

# =============================================================================
# STAGE A — ETL: build RAG-format SFT data + retrieval/embedding caches
# =============================================================================
if active A; then
  banner A "ETL — SFT data + retrieval caches"
  # RAG-format SFT (k=3 LOO few-shot + word-budget hint); train-only split.
  run python prepare_qwen_rag_sft.py --suffix qwen_rag
  # train+val SFT = train-only rows + the val rows (val rows already retrieve from
  # train, identical to inference); used to fine-tune the Qwen2.5-14B base.
  run "cat $L/sft_data/train_qwen_rag.jsonl $L/sft_data/val_qwen_rag.jsonl > $L/sft_data/train_qwen_rag_final.jsonl"
  # Mistral's chat template drops the system role -> merged-system (train-only) variants.
  run "python -c \"from build_mistral_sft import merge; from pathlib import Path; S=Path('$L/sft_data'); merge(S/'train_qwen_rag.jsonl',S/'train_qwen_rag_mistral.jsonl'); merge(S/'val_qwen_rag.jsonl',S/'val_qwen_rag_mistral.jsonl')\""
  # Retrieval/embedding caches for the selection arm (e5 + bge-m3 + TF-IDF, fused).
  run python retrieval_embed.py        # dense query/passage matrices -> emb_cache/
  run python retrieval_tfidf.py        # TF-IDF candidates for Aka_Gha / Lug_Uga
  run python retrieval_blend.py        # fused-retrieval candidate indices + scores
  run python build_v7_testpool.py      # merged train+val candidate pool for test
fi

# =============================================================================
# STAGE B — Selection base -> submission_v17_judgecol.csv
#   Selection subsets (Eng_Ken/Uga/Swa, Lug_Uga, Amh_Eth) answered by per-subset
#   selectors; then the v15->v16->v17 builds add the gen subsets + judge + Eng_Uga
#   routing. submission_v12_mbr16.csv is the committed checkpoint for the selection
#   arm — re-run the selectors below to regenerate it, or START_AT=C to reuse it.
# =============================================================================
if active B; then
  banner B "Selection base (per-subset selectors -> v17_judgecol)"
  # Per-subset selectors (produce the selection-subset answers in submission_v12_mbr16.csv):
  run python train_select_ranker2.py            # LambdaRank: Eng_Ken / Eng_Uga / Swa_Ken
  run python train_ce_reranker.py               # afro-xlmr cross-encoder: Lug_Uga
  run python deploy_lug_answer_ce.py            # apply Lug CE blend
  run python exp_blend_select.py                # linear blend: Amh_Eth + selection assembly -> v12
  run python exp_router_judge_deploy.py         # Eng_Uga gen/sel judge-router -> test_pred_router_judge_Eng_Uga.csv
  # NOTE: the Qwen2.5-14B train+val n32 samples (Stage C) are a prerequisite for
  # build_v15/_v17 below; if running B before C, run the Qwen2.5-14B block in C first.
  run python build_v15.py                       # v12 + Qwen2.5-14B n32 gen     -> v15_n32
  run python build_v15_judgecol.py              # + 7B judge column             -> v15_judgecol
  run python build_v16.py                       # + Eng_Uga routing             -> v16_router
  run python build_v17.py                       # + Qwen3 (2-way crossbase)     -> v17_crossbase
  run python build_v17_judgecol.py              # + judge over 2-way pool       -> v17_judgecol
fi

# =============================================================================
# STAGE C — Generation: 4 cross-base QLoRA models, MBR-decoded on the gen subsets
#   The --tag of each decode is the CONTRACT the build scripts read by exact filename.
#   Qwen2.5-14B is fine-tuned on train+val (n=32 decode); Qwen3/Gemma/Mistral on
#   train-only (n=16 decode). Together they form v23's 4-way cross-base pool.
# =============================================================================
if active C; then
  banner C "Generation — cross-base QLoRA + MBR decode"

  # --- Qwen2.5-14B, TRAIN+VAL, n=32 (also feeds the Stage B v15/v17 builds) ---
  run python train_qlora.py --model Qwen/Qwen2.5-14B-Instruct --run-name qwen25_14b_qlora_rag_final \
        --train-file train_qwen_rag_final.jsonl --val-file val_qwen_rag.jsonl $TR
  # one decode writes BOTH mbr_samples_<tag>.csv (pool) and test_pred_mbrdec_<tag>.csv
  # (single consensus pick, consumed by build_v15.py):
  run python exp_mbr_decode.py --model Qwen/Qwen2.5-14B-Instruct \
        --lora $L/adapters/qwen25_14b_qlora_rag_final/final $GS --n-samples 32 --tag 14b_final_test_n32

  # --- TRAIN-ONLY trio (n=16) -> v23 pool (tags: *_final_test_n16) ---
  run python train_qlora.py --model Qwen/Qwen3-14B --run-name qwen3_14b_qlora_rag \
        --train-file train_qwen_rag.jsonl --val-file val_qwen_rag.jsonl $TR
  run python exp_mbr_decode.py --model Qwen/Qwen3-14B \
        --lora $L/adapters/qwen3_14b_qlora_rag/final $GS --n-samples 16 --tag qwen3_14b_final_test_n16
  run python train_qlora.py --model unsloth/gemma-3-12b-it --run-name gemma3_12b_qlora_rag \
        --train-file train_qwen_rag.jsonl --val-file val_qwen_rag.jsonl $TR
  run python exp_mbr_decode.py --model unsloth/gemma-3-12b-it \
        --lora $L/adapters/gemma3_12b_qlora_rag/final $GS --n-samples 16 --tag gemma_final_test_n16
  run python train_qlora.py --model unsloth/Mistral-Nemo-Instruct-2407 --run-name mistral_nemo_qlora_rag \
        --train-file train_qwen_rag_mistral.jsonl --val-file val_qwen_rag_mistral.jsonl $TR
  run python exp_mbr_decode.py --model unsloth/Mistral-Nemo-Instruct-2407 \
        --lora $L/adapters/mistral_nemo_qlora_rag/final $GS --n-samples 16 --tag mistral_final_test_n16
fi

# =============================================================================
# STAGE D — Assemble the winning submission (v23)
# =============================================================================
if active D; then
  banner D "Assemble submission_v23_judgecol.csv"
  # v23 = v17 selection base + 4-way cross-base pool consensus (ROUGE cols) ...
  run python build_v23.py
  # ... + 7B-judge pick for the TargetLLM column
  run python build_v23_judgecol.py              # -> submission_v23_judgecol.csv  (the winning entry)
fi

# =============================================================================
# STAGE E — Verify the winning submission
# =============================================================================
if active E; then
  banner E "Verify submission_v23_judgecol.csv"
  run "python -c \"import pandas as pd; \
ss=pd.read_csv('../../SampleSubmission.csv'); \
f='submission_v23_judgecol.csv'; s=pd.read_csv('../submissions/'+f); \
assert len(s)==2618, len(s); \
assert set(s.ID)==set(ss.ID), 'ID mismatch'; \
assert all(s[c].notna().all() and (s[c].astype(str).str.strip()!='').all() for c in ['TargetR1F1','TargetRLF1','TargetLLM']), 'empty cells'; \
print(f'OK: {f} — 2618 rows, IDs match SampleSubmission, no empty cells')\""
fi
echo; echo "reproduce.sh complete (stages $START_AT..$STOP_AFTER)."
