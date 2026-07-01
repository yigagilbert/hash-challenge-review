# Submission Discovery - Somun

- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun`
- Team id: `team_005_somun`
- Leaderboard rank inferred from folder: `5`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- File count: 19
- Total size: 4.3 MB
- GPU required likely: Yes
- CPU fallback detected: No
- Internet calls detected: Yes
- API calls detected: No

## Key Files

### README files
- None detected

### Documentation/report files
- `DOCS - Ngọc Phạm.md`
- `submission_0.72/DOCS.md`

### Requirements/environment files
- `requirements-train - Ngọc Phạm.txt`
- `submission_0.72/requirements-agg.txt`
- `submission_0.72/requirements-serve.txt`
- `submission_0.72/requirements-train.txt`

### Notebook files
- None detected

### Python/shell code
- `submission_0.72/config.py`
- `submission_0.72/generate_rag_datasets.py`
- `submission_0.72/main.py`
- `submission_0.72/prompt.py`
- `submission_0.72/retrieval.py`
- `submission_0.72/vllm_inference.py`
- `submission_0.72/vote_exps.py`

### Inference entry point candidates
- `submission_0.72/generate_rag_datasets.py`
- `submission_0.72/vllm_inference.py`
- `submission_0.72/vote_exps.py`

### Model/checkpoint/tokenizer files
- None detected

### Model references detected in text/config
- `14B/27B`
- `GPUs/terminals`
- `McGill-NLP/AfriE5-Large-instruct`
- `Qwen/Qwen3-14B`
- `Qwen/Qwen3-32B`
- `Qwen/Qwen3.5-27B`
- `Qwen3/Qwen3.5`
- `STI/HIV`
- `configs/qwen35_27b_k5.yaml`
- `configs/qwen3_14b_k3.yaml`
- `configs/qwen3_14b_k5.yaml`
- `configs/qwen3_32b_k5.yaml`
- `data/Test.csv`
- `data/Train.csv`
- `data/Val.csv`
- `download.pytorch.org/whl`
- `hub/Qwen3-14B`
- `hub/Qwen3-32B`
- `hub/Qwen3.5-27B`
- `k/total`
- `mnt/somun`
- `ms/row`
- `out/adapters`
- `out/preds`
- `out/test_k3.jsonl`
- `out/test_k5.jsonl`
- `out/train_k3.jsonl`
- `out/train_k5.jsonl`
- `submission_0.72/DOCS.md`
- `submission_0.72/config.py`
- `submission_0.72/configs`
- `submission_0.72/generate_rag_datasets.py`
- `submission_0.72/main.py`
- `submission_0.72/prompt.py`
- `submission_0.72/requirements-agg.txt`
- `submission_0.72/requirements-serve.txt`
- `submission_0.72/requirements-train.txt`
- `submission_0.72/retrieval.py`
- `submission_0.72/vllm_inference.py`
- `submission_0.72/vote_exps.py`
- `transformers/trl`
- `usr/bin`
- `venv-agg/bin`
- `venv-serve/bin`
- `venv-train/bin`

### Prediction/submission CSV files
- `submission - Ngọc Phạm.csv`

### Archives
- None detected

### Suspicious or review-sensitive files
- None detected

## Largest Files
- `submission - Ngọc Phạm.csv` - 4.3 MB
- `DOCS - Ngọc Phạm.md` - 6.7 KB
- `submission_0.72/DOCS.md` - 6.7 KB
- `.DS_Store` - 6.0 KB
- `submission_0.72/main.py` - 3.6 KB
- `submission_0.72/generate_rag_datasets.py` - 3.3 KB
- `submission_0.72/vllm_inference.py` - 2.9 KB
- `submission_0.72/retrieval.py` - 2.7 KB
- `submission_0.72/vote_exps.py` - 2.6 KB
- `submission_0.72/config.py` - 2.3 KB
- `submission_0.72/prompt.py` - 1.8 KB
- `submission_0.72/configs/qwen35_27b_k5.yaml` - 592 B
- `submission_0.72/configs/qwen3_32b_k5.yaml` - 445 B
- `submission_0.72/configs/qwen3_14b_k5.yaml` - 444 B
- `requirements-train - Ngọc Phạm.txt` - 324 B

## Static Flags
### Api Calls
- None detected
### Network Calls
- `requirements-train - Ngọc Phạm.txt:2` --extra-index-url https://download.pytorch.org/whl/cu128
- `submission_0.72/requirements-serve.txt:3` --extra-index-url https://download.pytorch.org/whl/cu128
- `submission_0.72/requirements-train.txt:2` --extra-index-url https://download.pytorch.org/whl/cu128
### Hardcoded Paths
- `DOCS - Ngọc Phạm.md:87` (default `/mnt/somun/hub/<name>`):
- `DOCS - Ngọc Phạm.md:89` hf download Qwen/Qwen3-14B    --local-dir /mnt/somun/hub/Qwen3-14B
- `DOCS - Ngọc Phạm.md:90` hf download Qwen/Qwen3-32B    --local-dir /mnt/somun/hub/Qwen3-32B
- `DOCS - Ngọc Phạm.md:91` hf download Qwen/Qwen3.5-27B  --local-dir /mnt/somun/hub/Qwen3.5-27B
- `submission_0.72/DOCS.md:87` (default `/mnt/somun/hub/<name>`):
- `submission_0.72/DOCS.md:89` hf download Qwen/Qwen3-14B    --local-dir /mnt/somun/hub/Qwen3-14B
- `submission_0.72/DOCS.md:90` hf download Qwen/Qwen3-32B    --local-dir /mnt/somun/hub/Qwen3-32B
- `submission_0.72/DOCS.md:91` hf download Qwen/Qwen3.5-27B  --local-dir /mnt/somun/hub/Qwen3.5-27B
- `submission_0.72/configs/qwen35_27b_k5.yaml:4` base_model: /mnt/somun/hub/Qwen3.5-27B
- `submission_0.72/configs/qwen3_14b_k5.yaml:3` base_model: /mnt/somun/hub/Qwen3-14B
- `submission_0.72/configs/qwen3_32b_k5.yaml:3` base_model: /mnt/somun/hub/Qwen3-32B
### Gpu Terms
- `DOCS - Ngọc Phạm.md:4` datasets → fine-tune a few models with Unsloth → generate with vLLM → combine
- `DOCS - Ngọc Phạm.md:10` - **Fine-tunes:** three single-GPU Unsloth LoRA runs — Qwen3-14B, Qwen3-32B and
- `DOCS - Ngọc Phạm.md:39` main.py                   Unsloth LoRA fine-tune for one run (single GPU)
- `DOCS - Ngọc Phạm.md:40` vllm_inference.py         greedy vLLM generation, one CSV per saved step
- `DOCS - Ngọc Phạm.md:72` - **A single 80GB GPU (A100 / H100) is sufficient.** Unsloth trains on one GPU
- `DOCS - Ngọc Phạm.md:75` - Three environments (Unsloth training, vLLM serving and CPU voting). Pinned
- `DOCS - Ngọc Phạm.md:76` versions — transformers 5.2 / trl 0.24 / unsloth 2026.6.9 / vLLM 0.19 — are
- `DOCS - Ngọc Phạm.md:96` > **Import order:** `main.py` imports `unsloth` before transformers/trl on
- `DOCS - Ngọc Phạm.md:101` Pick one free GPU per fine-tune (Unsloth is single-GPU); the three runs are
- `DOCS - Ngọc Phạm.md:103` Unsloth + sentence-transformers; `serve` env = vLLM.
- `DOCS - Ngọc Phạm.md:107` CUDA_VISIBLE_DEVICES=0 python generate_rag_datasets.py \
- `DOCS - Ngọc Phạm.md:115` CUDA_VISIBLE_DEVICES=0 python main.py --config configs/qwen3_14b_k5.yaml \
- `DOCS - Ngọc Phạm.md:117` CUDA_VISIBLE_DEVICES=1 python main.py --config configs/qwen3_32b_k5.yaml \
- `DOCS - Ngọc Phạm.md:119` CUDA_VISIBLE_DEVICES=2 python main.py --config configs/qwen35_27b_k5.yaml \
- `DOCS - Ngọc Phạm.md:126` CUDA_VISIBLE_DEVICES=0 python vllm_inference.py --config configs/qwen3_14b_k5.yaml \
- `DOCS - Ngọc Phạm.md:128` CUDA_VISIBLE_DEVICES=1 python vllm_inference.py --config configs/qwen3_32b_k5.yaml \
- `DOCS - Ngọc Phạm.md:130` CUDA_VISIBLE_DEVICES=2 python vllm_inference.py --config configs/qwen35_27b_k5.yaml \
- `requirements-train - Ngọc Phạm.txt:1` # Training (Unsloth single-GPU). Versions match what loads Qwen3/Qwen3.5.
- `requirements-train - Ngọc Phạm.txt:4` unsloth==2026.6.9
- `submission_0.72/DOCS.md:4` datasets → fine-tune a few models with Unsloth → generate with vLLM → combine
- `submission_0.72/DOCS.md:10` - **Fine-tunes:** three single-GPU Unsloth LoRA runs — Qwen3-14B, Qwen3-32B and
- `submission_0.72/DOCS.md:39` main.py                   Unsloth LoRA fine-tune for one run (single GPU)
- `submission_0.72/DOCS.md:40` vllm_inference.py         greedy vLLM generation, one CSV per saved step
- `submission_0.72/DOCS.md:72` - **A single 80GB GPU (A100 / H100) is sufficient.** Unsloth trains on one GPU
- `submission_0.72/DOCS.md:75` - Three environments (Unsloth training, vLLM serving and CPU voting). Pinned
### Suspicious Names
- `submission_0.72/generate_rag_datasets.py:40` return [[(corpus.questions[j], corpus.answers[j]) for j in idxs] for idxs in picks]
- `submission_0.72/retrieval.py:23` answers: list[str]
- `submission_0.72/retrieval.py:50` def build_corpus(self, ids, questions, answers, subsets) -> Corpus:
- `submission_0.72/retrieval.py:51` c = Corpus(list(ids), list(questions), list(answers), list(subsets))
