# Submission Discovery - Nailiw

- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#3 Nailiw`
- Team id: `team_003_nailiw`
- Leaderboard rank inferred from folder: `3`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- File count: 32
- Total size: 4.3 MB
- GPU required likely: Yes
- CPU fallback detected: No
- Internet calls detected: Yes
- API calls detected: Yes

## Key Files

### README files
- `Nailiw_Solution/README.md`
- `README - Hùng Phạm Vũ.md`

### Documentation/report files
- None detected

### Requirements/environment files
- `Nailiw_Solution/pyproject.toml`
- `pyproject - Hùng Phạm Vũ.toml`

### Notebook files
- None detected

### Python/shell code
- `Nailiw_Solution/lib/__init__.py`
- `Nailiw_Solution/lib/prompts.py`
- `Nailiw_Solution/lib/rankfuse.py`
- `Nailiw_Solution/lib/retrieval.py`
- `Nailiw_Solution/lib/settings.py`
- `Nailiw_Solution/stages/01_build_corpus.py`
- `Nailiw_Solution/stages/02_attach_exemplars.py`
- `Nailiw_Solution/stages/03_unsloth_finetune.py`
- `Nailiw_Solution/stages/04_vllm_generate.py`
- `Nailiw_Solution/stages/05_rank_fuse.py`
- `Nailiw_Solution/scripts/run_all.sh`

### Inference entry point candidates
- `Nailiw_Solution/scripts/run_all.sh`
- `Nailiw_Solution/stages/04_vllm_generate.py`

### Model/checkpoint/tokenizer files
- None detected

### Model references detected in text/config
- `McGill-NLP/AfriE5-Large-instruct`
- `Nailiw_Solution/README.md`
- `Nailiw_Solution/lib`
- `Nailiw_Solution/pyproject.toml`
- `Nailiw_Solution/recipes`
- `Nailiw_Solution/requirements`
- `Nailiw_Solution/scripts`
- `Nailiw_Solution/stages`
- `STI/HIV`
- `adapters/exp0`
- `bin/activate`
- `chrF/RRF`
- `data/train_exp0.jsonl`
- `download.pytorch.org/whl`
- `ids/sentences`
- `lib/retrieval.py`
- `mnt/zindi`
- `models/base`
- `raw/Train.csv`
- `raw/Wikipedia.csv`
- `recipes/exp`
- `recipes/exp0.yaml`
- `recipes/pool.yaml`
- `requirements/agg.txt`
- `requirements/serve.txt`
- `requirements/train.txt`
- `scripts/run_all.sh`
- `stages/01_build_corpus.py`
- `stages/02_attach_exemplars.py`
- `stages/03_unsloth_finetune.py`
- `stages/04_vllm_generate.py`
- `stages/05_rank_fuse.py`
- `usr/bin`
- `venv-agg/bin`
- `venv-serve/bin`
- `venv-train/bin`

### Prediction/submission CSV files
- `16_swapppp - Hùng Phạm Vũ.csv`

### Archives
- None detected

### Suspicious or review-sensitive files
- None detected

## Largest Files
- `16_swapppp - Hùng Phạm Vũ.csv` - 4.3 MB
- `.DS_Store` - 6.0 KB
- `Nailiw_Solution/README.md` - 5.2 KB
- `README - Hùng Phạm Vũ.md` - 5.2 KB
- `Nailiw_Solution/stages/04_vllm_generate.py` - 5.0 KB
- `Nailiw_Solution/stages/03_unsloth_finetune.py` - 4.0 KB
- `Nailiw_Solution/stages/02_attach_exemplars.py` - 3.9 KB
- `Nailiw_Solution/scripts/run_all.sh` - 3.3 KB
- `Nailiw_Solution/lib/rankfuse.py` - 3.2 KB
- `Nailiw_Solution/lib/settings.py` - 3.1 KB
- `Nailiw_Solution/lib/prompts.py` - 2.9 KB
- `Nailiw_Solution/lib/retrieval.py` - 2.6 KB
- `Nailiw_Solution/stages/01_build_corpus.py` - 2.6 KB
- `Nailiw_Solution/stages/05_rank_fuse.py` - 2.3 KB
- `Nailiw_Solution/recipes/exp8.yaml` - 665 B

## Static Flags
### Api Calls
- `Nailiw_Solution/stages/01_build_corpus.py:5` single JSONL of OpenAI-style {messages: [...]} rows that downstream stages
### Network Calls
- `16_swapppp - Hùng Phạm Vũ.csv:2` ID_TS_Aka_Gha_A3B1799D,"Nneɛma bi a wɔde bɛyɛ nkyerɛkyerɛ nneɛma, adwumayɛbea ahorow, ne akuo ahorow a wɔreyɛ adwuma de asiw GBV ano ni: Planned Parenthood Association of Ghana (PPAG): https://www.ppag-gh.org/nu/ de nneɛma ne nhyiam ahorow a ɛfa GBV ano a wosi
- `16_swapppp - Hùng Phạm Vũ.csv:15` ID_TS_Aka_Gha_8B9D2434,"Yiw, wɛbsaet ne app ahorow pii wɔ hɔ a wɔkamfo kyerɛ sɛ wɔmfa nsua nna mu yareɛ ano aduru ne nkyerɛkyerɛ ho ade, a nea ɛka ho ne: Planned Parenthood Association of Ghana (PPAG): https://www.ppag-gh.org/nu/ de nneɛma ne nsɛm a ɛfa nna mu
- `Nailiw_Solution/README.md:124` * <https://www.kaggle.com/competitions/nlp-getting-started>
- `Nailiw_Solution/README.md:125` * <https://www.kaggle.com/competitions/contradictory-my-dear-watson>
- `Nailiw_Solution/README.md:126` * <https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating>
- `Nailiw_Solution/README.md:127` * <https://www.kaggle.com/competitions/google-quest-challenge>
- `Nailiw_Solution/requirements/serve.txt:5` --extra-index-url https://download.pytorch.org/whl/cu124
- `Nailiw_Solution/requirements/train.txt:5` --extra-index-url https://download.pytorch.org/whl/cu124
- `README - Hùng Phạm Vũ.md:124` * <https://www.kaggle.com/competitions/nlp-getting-started>
- `README - Hùng Phạm Vũ.md:125` * <https://www.kaggle.com/competitions/contradictory-my-dear-watson>
- `README - Hùng Phạm Vũ.md:126` * <https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating>
- `README - Hùng Phạm Vũ.md:127` * <https://www.kaggle.com/competitions/google-quest-challenge>
### Hardcoded Paths
- `Nailiw_Solution/README.md:34` workspace under `/mnt/zindi`:
- `Nailiw_Solution/README.md:37` /mnt/zindi/
- `Nailiw_Solution/README.md:92` --dataset-jsonl /mnt/zindi/data/train_exp0.jsonl \
- `Nailiw_Solution/README.md:93` --out-dir       /mnt/zindi/adapters/exp0
- `Nailiw_Solution/recipes/_template.yaml:8` base_model: /mnt/zindi/models/base/<base-folder>
- `Nailiw_Solution/recipes/exp0.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.5-27B
- `Nailiw_Solution/recipes/exp1.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.5-27B
- `Nailiw_Solution/recipes/exp2.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.5-27B
- `Nailiw_Solution/recipes/exp3.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.6-27B
- `Nailiw_Solution/recipes/exp4.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.6-27B
- `Nailiw_Solution/recipes/exp5.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.6-27B
- `Nailiw_Solution/recipes/exp6.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.5-9B
- `Nailiw_Solution/recipes/exp7.yaml:7` base_model: /mnt/zindi/models/base/Qwen3.5-9B
- `Nailiw_Solution/recipes/exp8.yaml:7` base_model: /mnt/zindi/models/base/gemma-3-27b-it
- `Nailiw_Solution/recipes/exp9.yaml:7` base_model: /mnt/zindi/models/base/gemma-3-27b-it
- `Nailiw_Solution/scripts/run_all.sh:9` WORK="${WORK:-/mnt/zindi}"
- `README - Hùng Phạm Vũ.md:34` workspace under `/mnt/zindi`:
- `README - Hùng Phạm Vũ.md:37` /mnt/zindi/
- `README - Hùng Phạm Vũ.md:92` --dataset-jsonl /mnt/zindi/data/train_exp0.jsonl \
- `README - Hùng Phạm Vũ.md:93` --out-dir       /mnt/zindi/adapters/exp0
### Gpu Terms
- `Nailiw_Solution/README.md:54` separation between Unsloth training, vLLM serving and CPU-only
- `Nailiw_Solution/README.md:68` Pinned versions live in `requirements/*.txt`. CUDA 12.4 wheels are
- `Nailiw_Solution/README.md:71` ## 4. [Nailiw] - SFT (unsloth)
- `Nailiw_Solution/README.md:73` Each candidate is trained by `stages/03_unsloth_finetune.py`, a thin
- `Nailiw_Solution/README.md:74` class around `unsloth.FastLanguageModel` + `trl.SFTTrainer`. The
- `Nailiw_Solution/README.md:90` python stages/03_unsloth_finetune.py \
- `Nailiw_Solution/README.md:98` `stages/04_vllm_generate.py` re-retrieves the exemplars for the test
- `Nailiw_Solution/README.md:99` split, re-renders the Markdown prompt, and feeds it to a vLLM engine
- `Nailiw_Solution/README.md:130` and to the open-source maintainers of Unsloth, vLLM, AfriE5, PEFT and
- `Nailiw_Solution/lib/retrieval.py:25` device: str = "cuda",
- `Nailiw_Solution/pyproject.toml:8` description = "Multilingual SRH-QA via Unsloth LoRA + chrF reciprocal-rank fusion"
- `Nailiw_Solution/requirements/serve.txt:1` # Inference phase (vLLM). Install into a fresh python -m venv:
- `Nailiw_Solution/requirements/serve.txt:7` vllm==0.6.4.post1
- `Nailiw_Solution/requirements/train.txt:1` # Training phase (Unsloth). Install into a fresh python -m venv:
- `Nailiw_Solution/requirements/train.txt:7` unsloth>=2025.5.0
- `Nailiw_Solution/scripts/run_all.sh:66` python "${ROOT}/stages/03_unsloth_finetune.py" \
- `Nailiw_Solution/scripts/run_all.sh:75` python "${ROOT}/stages/04_vllm_generate.py" \
- `Nailiw_Solution/stages/03_unsloth_finetune.py:2` """Stage 03 — Unsloth LoRA fine-tune driven by a recipe YAML."""
- `Nailiw_Solution/stages/03_unsloth_finetune.py:22` """Encapsulates an Unsloth FastLanguageModel run."""
- `Nailiw_Solution/stages/03_unsloth_finetune.py:30` from unsloth import FastLanguageModel  # local import
- `Nailiw_Solution/stages/03_unsloth_finetune.py:45` use_gradient_checkpointing="unsloth",
- `Nailiw_Solution/stages/04_vllm_generate.py:2` """Stage 04 — batched vLLM generation against a LoRA adapter."""
- `Nailiw_Solution/stages/04_vllm_generate.py:25` """Glue around vllm.LLM that knows how to load Nailiw's recipe."""
- `Nailiw_Solution/stages/04_vllm_generate.py:33` from vllm import LLM, SamplingParams
- `Nailiw_Solution/stages/04_vllm_generate.py:34` from vllm.lora.request import LoRARequest
### Suspicious Names
- `Nailiw_Solution/README.md:3` ## 1. [Nailiw] - Solution
- `Nailiw_Solution/README.md:28` cross-subset leakage.
- `Nailiw_Solution/lib/prompts.py:59` f"Treat the Sources block as the only legitimate ground truth: lift exact "
- `Nailiw_Solution/lib/prompts.py:60` f"wording from it where it answers the question, do not insert disclaimers, "
- `README - Hùng Phạm Vũ.md:3` ## 1. [Nailiw] - Solution
- `README - Hùng Phạm Vũ.md:28` cross-subset leakage.
