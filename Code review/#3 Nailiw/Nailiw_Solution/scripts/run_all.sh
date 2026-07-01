#!/usr/bin/env bash
# End-to-end driver. Assumes the three venvs already exist:
#   .venv-train  -- pip install -r requirements/train.txt
#   .venv-serve  -- pip install -r requirements/serve.txt
#   .venv-agg    -- pip install -r requirements/agg.txt
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-/mnt/zindi}"
DATA="${DATA:-${WORK}/data}"
ADAPTERS="${ADAPTERS:-${WORK}/adapters}"
PREDS="${PREDS:-${WORK}/preds}"
TP_SIZE="${TP_SIZE:-4}"
RECIPES="${RECIPES:-${ROOT}/recipes}"

POOL=$(python3 - <<'PY'
import yaml, pathlib, os
pool = yaml.safe_load(pathlib.Path(os.environ['RECIPES']) / 'pool.yaml').read_text() if False else None
# resolved below
PY
)

# Read pool order from pool.yaml
mapfile -t POOL_IDS < <(python3 -c "import yaml; print('\n'.join(yaml.safe_load(open('${RECIPES}/pool.yaml'))['candidates']))")
echo "[run_all] cand pool order: ${POOL_IDS[*]}"

mkdir -p "${DATA}" "${ADAPTERS}" "${PREDS}"

activate () { source "${ROOT}/.venv-${1}/bin/activate"; }

# ---------------------------------------------------------------------------
# Stage 01 — base corpus (single shared copy)
# ---------------------------------------------------------------------------
if [[ ! -f "${DATA}/base.jsonl" ]]; then
  activate train
  python "${ROOT}/stages/01_build_corpus.py" \
      --train-csv  "${WORK}/raw/Train.csv" \
      --wiki-csv   "${WORK}/raw/Wikipedia.csv" \
      --out-jsonl  "${DATA}/base.jsonl"
  deactivate
fi

# ---------------------------------------------------------------------------
# Per-cand: Stage 02 -> Stage 03 -> Stage 04
# ---------------------------------------------------------------------------
for ID in "${POOL_IDS[@]}"; do
  RECIPE="${RECIPES}/${ID}.yaml"
  TRAIN_JSONL="${DATA}/train_${ID}.jsonl"
  ADAPTER_DIR="${ADAPTERS}/${ID}"
  PRED_CSV="${PREDS}/${ID}.csv"

  N_SHOTS=$(python3 -c "import yaml; print(yaml.safe_load(open('${RECIPE}'))['n_shots'])")

  if [[ ! -f "${TRAIN_JSONL}" ]]; then
    activate train
    python "${ROOT}/stages/02_attach_exemplars.py" \
        --in-jsonl  "${DATA}/base.jsonl" \
        --out-jsonl "${TRAIN_JSONL}" \
        --pool-csv  "${WORK}/raw/Train.csv" \
        --n-shots   "${N_SHOTS}"
    deactivate
  fi

  if [[ ! -d "${ADAPTER_DIR}/checkpoint-final" ]]; then
    activate train
    python "${ROOT}/stages/03_unsloth_finetune.py" \
        --recipe-yaml     "${RECIPE}" \
        --dataset-jsonl   "${TRAIN_JSONL}" \
        --out-dir         "${ADAPTER_DIR}"
    deactivate
  fi

  if [[ ! -f "${PRED_CSV}" ]]; then
    activate serve
    python "${ROOT}/stages/04_vllm_generate.py" \
        --recipe-yaml   "${RECIPE}" \
        --adapter-dir   "${ADAPTER_DIR}/checkpoint-final" \
        --test-jsonl    "${DATA}/test.jsonl" \
        --pool-csv      "${WORK}/raw/Train.csv" \
        --out-csv       "${PRED_CSV}" \
        --tp-size       "${TP_SIZE}"
    deactivate
  fi
done

# ---------------------------------------------------------------------------
# Stage 05 — fuse
# ---------------------------------------------------------------------------
activate agg
CAND_ARGS=()
for ID in "${POOL_IDS[@]}"; do
  CAND_ARGS+=( --cand-csvs "${PREDS}/${ID}.csv" )
done
python "${ROOT}/stages/05_rank_fuse.py" \
    "${CAND_ARGS[@]}" \
    --out-csv  "${ROOT}/submission.csv" \
    --diag-json "${WORK}/fusion_diag.json"
deactivate

echo "[run_all] submission.csv ready at ${ROOT}/submission.csv"
