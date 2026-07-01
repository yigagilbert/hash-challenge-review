#!/usr/bin/env bash
set -euo pipefail
WS=${WORKSPACE:-/srv/lananh}

cd "$(dirname "$0")/.."

if ! command -v llamafactory-cli > /dev/null 2>&1 ; then
    echo "[2] installing LlamaFactory in editable mode from ./LlamaFactory"
    (cd LlamaFactory && pip install -e ".[deepspeed]")
fi

for cfg in LlamaFactory/configs/lananh/q35_27b_n5.yaml \
           LlamaFactory/configs/lananh/q36_27b_n5.yaml \
           LlamaFactory/configs/lananh/q3_32b_n5.yaml \
           LlamaFactory/configs/lananh/q35_27b_n7.yaml \
           LlamaFactory/configs/lananh/q36_27b_n7.yaml \
           LlamaFactory/configs/lananh/q3_32b_n7.yaml ; do
    id=$(grep -E '^id:' "$cfg" | awk '{print $2}')
    echo "──────────────────────────────────────────────"
    echo "[2]  Training  $id  ($cfg)"
    echo "──────────────────────────────────────────────"
    python -m pipeline.train_lf --config "$cfg" --workspace "$WS"
done
echo "[2] all 6 LoRA adapters saved to $WS/adapters/"
