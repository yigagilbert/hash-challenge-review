# Somun — Multilingual Health-QA (Zindi MSRH)

A compact, retrieval-augmented LoRA fine-tuning pipeline: build RAG few-shot
datasets → fine-tune a few models with Unsloth → generate with vLLM → combine
their predictions with a **token-agreement vote**.

## 1. What it is

- **Retriever:** AfriE5-Large-instruct, k = 5 few-shot exemplars.
- **Fine-tunes:** three single-GPU Unsloth LoRA runs — Qwen3-14B, Qwen3-32B and
  Qwen3.5-27B — the 27B run contributing two saved steps, for **four prediction
  sets** in total.
- **Combine:** a per-row token-agreement vote over the four prediction sets (§4).
- **Layout:** flat scripts + three small libraries (`config` / `prompt` /
  `retrieval`); cosine LR; greedy decoding.

## 2. The three runs → four prediction sets

One YAML in `configs/` describes one fine-tuning run; a run writes one
prediction CSV per saved step listed under `infer.steps`.

| Prediction set | Base | K | step |
|---|---|---|---|
| `qwen3_14b_k5_s3900`   | Qwen3-14B    | 5 | 3900 |
| `qwen3_32b_k5_s3900`   | Qwen3-32B    | 5 | 3900 |
| `qwen35_27b_k5_s3600`  | Qwen3.5-27B  | 5 | 3600 |
| `qwen35_27b_k5_s3900`  | Qwen3.5-27B  | 5 | 3900 |

Decorrelation axes: **architecture** (Qwen3 vs Qwen3.5), **scale** (14B/27B/32B),
and **training-time snapshot** (two steps of the 27B run around its dev plateau).

## 3. Files

```
config.py                 RunConfig loader (one per YAML)
prompt.py                 system prompt + formatted RAG prompt
retrieval.py              AfriE5 encoder + scope-aware retrieval
generate_rag_datasets.py  build train_k5.jsonl + test_k5.jsonl (shared, run once)
main.py                   Unsloth LoRA fine-tune for one run (single GPU)
vllm_inference.py         greedy vLLM generation, one CSV per saved step
vote_exps.py              token-agreement vote -> submission.csv
```

Only `configs/` (one YAML per run) and `data/` (Zindi CSVs) are folders; every
module and entry script sits at the top level. There is no all-in-one launcher —
run the four steps explicitly (§6).

Prompt layout (identical at train & inference): a numbered `Reference examples`
block + `Question:` / `Answer:`. Retrieval scope: train
self-excludes; val retrieves from train; test from train+val.

## 4. Combining the predictions — token-agreement vote

Per Test row, for N model predictions:

```
score(i) = #{ token in set(pred_i) : it appears in >= 2 of the other predictions }
pick      = argmax_i score(i)        # ties -> most-corroborated, then input order
```

Each prediction is scored by how many of its unique tokens are corroborated by
at least two of the other predictions; the highest-scoring prediction is kept
(`vote_exps.py`). Why it fits this task:
- no scorer or embedding model is needed at vote time → ~1 ms/row, trivial deps;
- it operates on whitespace tokens, so it behaves consistently across the
  English / Swahili / Luganda / Akan / Amharic subsets even when surface
  tokenisation is unstable;
- `--min-support` (default 2) sets how much agreement a token needs to count.

## 5. Hardware & setup

- **A single 80GB GPU (A100 / H100) is sufficient.** Unsloth trains on one GPU
  (multi-GPU SFT unsupported); each 14B/27B/32B run + a rank-64 LoRA fits in
  80GB. Extra GPUs only let the three runs go in parallel (one per GPU).
- Three environments (Unsloth training, vLLM serving and CPU voting). Pinned
  versions — transformers 5.2 / trl 0.24 / unsloth 2026.6.9 / vLLM 0.19 — are
  what actually load the Qwen3/Qwen3.5 architectures. Create them once:
  ```bash
  python3.11 -m venv .venv-train && . .venv-train/bin/activate \
      && pip install -r requirements-train.txt && deactivate
  python3.11 -m venv .venv-serve && . .venv-serve/bin/activate \
      && pip install -r requirements-serve.txt && deactivate
  python3.11 -m venv .venv-agg   && . .venv-agg/bin/activate \
      && pip install -r requirements-agg.txt && deactivate
  ```
- **Base models** — download and point each config's `train.base_model` at them
  (default `/mnt/somun/hub/<name>`):
  ```bash
  hf download Qwen/Qwen3-14B    --local-dir /mnt/somun/hub/Qwen3-14B
  hf download Qwen/Qwen3-32B    --local-dir /mnt/somun/hub/Qwen3-32B
  hf download Qwen/Qwen3.5-27B  --local-dir /mnt/somun/hub/Qwen3.5-27B
  ```
  `McGill-NLP/AfriE5-Large-instruct` is fetched automatically on first retrieval.
- Put the Zindi CSVs in `data/` (`Train.csv`, `Val.csv`, `Test.csv`).

> **Import order:** `main.py` imports `unsloth` before transformers/trl on
> purpose — otherwise the trainer rejects the model's EOS token at start-up.

## 6. Run — step by step

Pick one free GPU per fine-tune (Unsloth is single-GPU); the three runs are
independent and can go in parallel on separate GPUs/terminals. `train` env =
Unsloth + sentence-transformers; `serve` env = vLLM.

**Step 0 — build the shared RAG data** (once; `train` env, any GPU):
```bash
CUDA_VISIBLE_DEVICES=0 python generate_rag_datasets.py \
    --train-csv data/Train.csv --test-csv data/Test.csv --val-csv data/Val.csv \
    --n-shots 5 --out-dir out
# -> out/train_k5.jsonl , out/test_k5.jsonl
```

**Step 1 — fine-tune the three runs** (`train` env; one GPU each):
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/qwen3_14b_k5.yaml \
    --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_14b_k5
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/qwen3_32b_k5.yaml \
    --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_32b_k5
CUDA_VISIBLE_DEVICES=2 python main.py --config configs/qwen35_27b_k5.yaml \
    --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen35_27b_k5
```

**Step 2 — generate predictions** (`serve` env; one GPU each). Each run writes
one CSV per saved step, so the 27B run yields two — four prediction sets total:
```bash
CUDA_VISIBLE_DEVICES=0 python vllm_inference.py --config configs/qwen3_14b_k5.yaml \
    --adapters-root out/adapters/qwen3_14b_k5  --test-jsonl out/test_k5.jsonl --pred-dir out/preds
CUDA_VISIBLE_DEVICES=1 python vllm_inference.py --config configs/qwen3_32b_k5.yaml \
    --adapters-root out/adapters/qwen3_32b_k5  --test-jsonl out/test_k5.jsonl --pred-dir out/preds
CUDA_VISIBLE_DEVICES=2 python vllm_inference.py --config configs/qwen35_27b_k5.yaml \
    --adapters-root out/adapters/qwen35_27b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds
```

**Step 3 — token-agreement vote** (CPU; `agg` env):
```bash
python vote_exps.py --preds out/preds/*.csv --out submission.csv
# -> submission.csv  (ID,TargetRLF1,TargetR1F1,TargetLLM)
```

Approximate time (single 80GB GPU). With k = 5 the development plateau sits
later — training stops at the last needed step (~70% of the 3-epoch schedule,
≈2.1 epochs): 14B ~3–4 h, 27B ~14–20 h, 32B ~16–24 h on H100. Run the three
fine-tunes in parallel (one GPU each) and the wall-clock is the slowest one;
Steps 2–3 add ~20–30 min.
