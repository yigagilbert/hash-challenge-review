# Nailiw — Multilingual SRH-QA

## 1. [Nailiw] - Solution

The Nailiw entry trains ten supervised LoRA adapters on the supplied train
split and fuses their predictions with character-level rank fusion.
Adapters cover three backbone families — Qwen 3.5 (9B and 27B), Qwen 3.6
(27B) and Gemma 3 (27B) — at three exemplar densities: zero shots, five
shots and seven shots. Each prompt is rendered with a Markdown skeleton
(`## Task`, `## Sources`, `## Worked examples`, `## User question`,
`## Answer`) so models see a uniform layout regardless of how many
examples are attached.

Inference is fully greedy (temperature 0). Ten candidate CSVs are pooled
by a chrF-flavoured **Reciprocal Rank Fusion** in `stages/05_rank_fuse.py`:
each row builds a 10×10 character-n-gram F1 affinity matrix, ranks
candidates by their agreement mass, and selects the candidate with the
top RRF score (k = 60, orders 2-6). Because the fusion never tokenises,
it works as cleanly on Amharic and Akan as it does on English.

## 2. [Nailiw] - Dataset

* `Train.csv`, `Test.csv`, `SampleSubmission.csv` and `Wikipedia.csv`
  downloaded from the competition page exactly as supplied.
* No external corpora are introduced. Every assistant turn used during
  fine-tuning comes from `Train.csv`. Stage 02 reuses `Train.csv` as the
  exemplar pool with strict same-subset masking, so test rows never see
  cross-subset leakage.
* `lib/retrieval.py` calls **AfriE5-Large-instruct** for both training
  exemplar selection and test-time retrieval, ensuring consistency
  between the two phases.

Expected on-disk layout once `scripts/run_all.sh` has prepared the
workspace under `/mnt/zindi`:

```
/mnt/zindi/
├── raw/                    # Zindi CSVs (Train, Test, Wikipedia, …)
├── data/
│   ├── base.jsonl          # Stage 01 output
│   ├── train_exp0.jsonl    # Stage 02 outputs, one per candidate
│   ├── …
│   └── test.jsonl          # built once from Test.csv + Wikipedia.csv
├── adapters/<exp_id>/checkpoint-final/   # Stage 03 outputs
└── preds/<exp_id>.csv      # Stage 04 outputs
```

## 3. [Nailiw] - Requirements

* Hardware: a single 8×H100 node is sufficient. Stage 03 and Stage 04
  each lean on tensor parallelism (default `TP_SIZE=4`); the remaining
  GPUs may host parallel candidates.
* Software: three isolated virtual environments mirror the runtime
  separation between Unsloth training, vLLM serving and CPU-only
  aggregation. Create them once:

  ```bash
  python3.11 -m venv .venv-train && source .venv-train/bin/activate \
      && pip install -r requirements/train.txt && deactivate

  python3.11 -m venv .venv-serve && source .venv-serve/bin/activate \
      && pip install -r requirements/serve.txt && deactivate

  python3.11 -m venv .venv-agg && source .venv-agg/bin/activate \
      && pip install -r requirements/agg.txt && deactivate
  ```

  Pinned versions live in `requirements/*.txt`. CUDA 12.4 wheels are
  pulled from the official PyTorch index.

## 4. [Nailiw] - SFT (unsloth)

Each candidate is trained by `stages/03_unsloth_finetune.py`, a thin
class around `unsloth.FastLanguageModel` + `trl.SFTTrainer`. The
trainer:

* Loads the base in bfloat16 (no 4-bit), wraps every projection with a
  LoRA adapter of rank 128 / alpha 256 / dropout 0.10.
* Applies the chat template per recipe (`max_seq_len` of 4096 / 8192 /
  9216 depending on exemplar count) and trains for three epochs of
  cosine-decayed `adamw_torch_fused`.
* Saves every `save_every_n_steps` steps; `recipes/exp<N>.yaml` lists
  the `target_step` that will be loaded at inference time, picked from
  the development plateau of each backbone.

Drive it directly from a recipe:

```bash
source .venv-train/bin/activate
python stages/03_unsloth_finetune.py \
    --recipe-yaml   recipes/exp0.yaml \
    --dataset-jsonl /mnt/zindi/data/train_exp0.jsonl \
    --out-dir       /mnt/zindi/adapters/exp0
```

## 5. [Nailiw] - Inference

`stages/04_vllm_generate.py` re-retrieves the exemplars for the test
split, re-renders the Markdown prompt, and feeds it to a vLLM engine
loaded with the candidate's adapter as a `LoRARequest`. The sampling
parameters are temperature 0, max-new-tokens 512, and the model-specific
stop tokens.

`stages/05_rank_fuse.py` then pools every candidate CSV using
`lib.rankfuse.RankFusion`. The final artefact is the file
`submission.csv` next to this README.

A one-shot driver is provided:

```bash
bash scripts/run_all.sh
```

It reads `recipes/pool.yaml`, walks every entry in order, and triggers
Stages 02 → 03 → 04 → 05. Each stage is skipped if its expected
artefact already exists, so re-runs are idempotent.

## 6. [Nailiw] - Acknowledgement

Aspects of the layout and ensembling philosophy were inspired by
published baselines for several Kaggle NLP competitions, whose writeups
are linked here for reference:

* <https://www.kaggle.com/competitions/nlp-getting-started>
* <https://www.kaggle.com/competitions/contradictory-my-dear-watson>
* <https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating>
* <https://www.kaggle.com/competitions/google-quest-challenge>

Thanks to the Zindi organisers for the curated multilingual SRH dataset
and to the open-source maintainers of Unsloth, vLLM, AfriE5, PEFT and
the Hugging Face Transformers stack.
