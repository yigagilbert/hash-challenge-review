#!/usr/bin/env bash
set -euo pipefail
WS=${WORKSPACE:-/srv/lananh}

cd "$(dirname "$0")/.."
python -m pipeline.retrieve  --workspace "$WS" --k 3
python -m pipeline.demo_prep --workspace "$WS" --encoder "$WS/models/afrie5" --n 5
python -m pipeline.demo_prep --workspace "$WS" --encoder "$WS/models/afrie5" --n 7

echo "[1] done. Inspect $WS/data/{retrieval,n5,n7}/"
