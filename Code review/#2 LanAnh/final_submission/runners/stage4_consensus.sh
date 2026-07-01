#!/usr/bin/env bash
set -euo pipefail
WS=${WORKSPACE:-/srv/lananh}

cd "$(dirname "$0")/.."
python -m pipeline.consensus \
    --config LlamaFactory/configs/lananh/pool.yaml \
    --workspace "$WS" \
    --out "$WS/submission.csv"

echo
echo "✓ submission.csv written to $WS/submission.csv"
md5sum "$WS/submission.csv"
