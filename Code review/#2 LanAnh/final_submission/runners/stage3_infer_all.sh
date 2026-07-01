#!/usr/bin/env bash
set -euo pipefail
WS=${WORKSPACE:-/srv/lananh}

cd "$(dirname "$0")/.."

declare -a IDS=(
    q35_27b_n5
    q36_27b_n5
    q3_32b_n5
    q35_27b_n7
    q36_27b_n7
    q3_32b_n7
)

mkdir -p "$WS/predictions"

PIDS=()
for i in "${!IDS[@]}"; do
    id=${IDS[$i]}
    gpu=$i
    log=$WS/predictions/$id.log
    echo "  → [GPU $gpu] $id"
    python -m pipeline.batch_infer \
        --recipe LlamaFactory/configs/lananh/${id}.yaml --workspace "$WS" --gpu "$gpu" \
        > "$log" 2>&1 &
    PIDS+=($!)
done

echo "[3] launched ${#PIDS[@]} jobs — waiting…"
fail=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then fail=$((fail+1)); fi
done
echo "[3] done — failures: $fail"
ls -lh "$WS"/predictions/*/q*.csv | head -20
