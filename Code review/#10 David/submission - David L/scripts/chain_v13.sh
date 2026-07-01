#!/bin/bash
# Chain: wait for 14B train+val QLoRA training -> MBR-16 test inference -> build v13.
set -uo pipefail
cd "$(dirname "$0")"

TRAIN_PID=${1:?usage: chain_v13.sh <train_pid>}
ADAPTER=../outputs/adapters/qwen25_14b_qlora_rag_final/final

echo "[chain_v13] waiting for training pid $TRAIN_PID ..."
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 60; done
echo "[chain_v13] training process exited at $(date)"

# give the trainer a moment to flush, then verify the final adapter exists
sleep 30
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "[chain_v13] ERROR: $ADAPTER missing — training may have crashed. Aborting."
    exit 1
fi
echo "[chain_v13] final adapter found, starting test inference $(date)"

MKL_THREADING_LAYER=GNU python exp_mbr_decode.py \
    --model Qwen/Qwen2.5-14B-Instruct \
    --lora "$ADAPTER" \
    --subsets Aka_Gha Eng_Gha Eng_Eth \
    --split test --pool trainval \
    --n-samples 16 --quant \
    --tag 14b_final_test_n16 || { echo "[chain_v13] inference FAILED"; exit 1; }

python build_v13.py || { echo "[chain_v13] build FAILED"; exit 1; }
echo "[chain_v13] DONE $(date)"
