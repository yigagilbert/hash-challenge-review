# Submission Discovery - Obiti

- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#7 Obiti`
- Team id: `team_007_obiti`
- Leaderboard rank inferred from folder: `7`
- Detected submission type: `NOTEBOOK_ONLY`
- File count: 5
- Total size: 4.3 MB
- GPU required likely: Yes
- CPU fallback detected: No
- Internet calls detected: Yes
- API calls detected: No

## Key Files

### README files
- None detected

### Documentation/report files
- None detected

### Requirements/environment files
- None detected

### Notebook files
- `pipeline 2.ipynb`
- `pipeline.ipynb`
- `pipeline_Hiển_Nguyễn.ipynb`

### Python/shell code
- None detected

### Inference entry point candidates
- `pipeline 2.ipynb`
- `pipeline.ipynb`
- `pipeline_Hiển_Nguyễn.ipynb`

### Model/checkpoint/tokenizer files
- None detected

### Model references detected in text/config
- `RUN_HOME/models`
- `RUN_HOME/raw`
- `STI/HIV`
- `github.com/hiyouga`
- `human/gpt`
- `question/answer`
- `system/user`
- `workspace/healthqa`

### Prediction/submission CSV files
- `Q35_27B_v67case_ck1600_HEDGE_TTA_9 - Hiển Nguyễn.csv`

### Archives
- None detected

### Suspicious or review-sensitive files
- None detected

## Largest Files
- `Q35_27B_v67case_ck1600_HEDGE_TTA_9 - Hiển Nguyễn.csv` - 4.2 MB
- `pipeline_Hiển_Nguyễn.ipynb` - 22.0 KB
- `pipeline 2.ipynb` - 19.5 KB
- `pipeline.ipynb` - 19.5 KB
- `.DS_Store` - 6.0 KB

## Static Flags
### Api Calls
- None detected
### Network Calls
- `pipeline 2.ipynb:122` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
- `pipeline.ipynb:122` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
- `pipeline_Hiển_Nguyễn.ipynb:132` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
### Hardcoded Paths
- `pipeline 2.ipynb:50` "Everything is keyed off `$RUN_HOME` (default `/workspace/healthqa`). Paths and\n",
- `pipeline 2.ipynb:67` "HOME = Path(os.environ.get(\"RUN_HOME\", \"/workspace/healthqa\"))\n",
- `pipeline.ipynb:50` "Everything is keyed off `$RUN_HOME` (default `/workspace/healthqa`). Paths and\n",
- `pipeline.ipynb:67` "HOME = Path(os.environ.get(\"RUN_HOME\", \"/workspace/healthqa\"))\n",
- `pipeline_Hiển_Nguyễn.ipynb:54` "Everything is keyed off `$RUN_HOME` (default `/workspace/healthqa`). Paths and\n",
- `pipeline_Hiển_Nguyễn.ipynb:73` "HOME = Path(os.environ.get(\"RUN_HOME\", \"/workspace/healthqa\"))\n",
### Gpu Terms
- `pipeline 2.ipynb:40` "hours; a single 80 GB card is enough for the vLLM generation pass.\n"
- `pipeline 2.ipynb:107` "Two stacks that do not share a torch ABI: LlamaFactory for training, vLLM for\n",
- `pipeline 2.ipynb:122` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
- `pipeline 2.ipynb:124` "# %pip install -q vllm==0.19.*           # serving stack — separate env recommended\n",
- `pipeline 2.ipynb:398` "    flash_attn: fa2\n",
- `pipeline 2.ipynb:399` "    deepspeed: {BUILD / 'ds_z2.json'}\n",
- `pipeline 2.ipynb:416` "## 6 · Generate with vLLM\n",
- `pipeline 2.ipynb:430` "from vllm import LLM, SamplingParams\n",
- `pipeline 2.ipynb:431` "from vllm.lora.request import LoRARequest\n",
- `pipeline.ipynb:40` "hours; a single 80 GB card is enough for the vLLM generation pass.\n"
- `pipeline.ipynb:107` "Two stacks that do not share a torch ABI: LlamaFactory for training, vLLM for\n",
- `pipeline.ipynb:122` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
- `pipeline.ipynb:124` "# %pip install -q vllm==0.19.*           # serving stack — separate env recommended\n",
- `pipeline.ipynb:398` "    flash_attn: fa2\n",
- `pipeline.ipynb:399` "    deepspeed: {BUILD / 'ds_z2.json'}\n",
- `pipeline.ipynb:416` "## 6 · Generate with vLLM\n",
- `pipeline.ipynb:430` "from vllm import LLM, SamplingParams\n",
- `pipeline.ipynb:431` "from vllm.lora.request import LoRARequest\n",
- `pipeline_Hiển_Nguyễn.ipynb:42` "hours; a single 80 GB card is enough for the vLLM generation pass.\n"
- `pipeline_Hiển_Nguyễn.ipynb:115` "Two stacks that do not share a torch ABI: LlamaFactory for training, vLLM for\n",
- `pipeline_Hiển_Nguyễn.ipynb:132` "# %pip install -q \"llamafactory[deepspeed,metrics]@git+https://github.com/hiyouga/LLaMA-Factory.git\"\n",
- `pipeline_Hiển_Nguyễn.ipynb:134` "# %pip install -q vllm==0.19.*           # serving stack — separate env recommended\n",
- `pipeline_Hiển_Nguyễn.ipynb:424` "    flash_attn: fa2\n",
- `pipeline_Hiển_Nguyễn.ipynb:425` "    deepspeed: {BUILD / 'ds_z2.json'}\n",
- `pipeline_Hiển_Nguyễn.ipynb:444` "## 6 · Generate with vLLM\n",
### Suspicious Names
- `pipeline 2.ipynb:8` "# 7th Place Solution — Health-QA (Zindi MSRH)\n",
- `pipeline 2.ipynb:141` "`PrecedentIndex` embeds the train pool once per language subset and answers\n",
- `pipeline 2.ipynb:460` "print(\"generated\", len(answer_by_id), \"answers\")\n"
- `pipeline 2.ipynb:482` "answers = [answer_by_id.get(i, \"\") for i in order]\n",
- `pipeline 2.ipynb:486` "    submission[col] = answers\n",
- `pipeline.ipynb:8` "# 7th Place Solution — Health-QA (Zindi MSRH)\n",
- `pipeline.ipynb:141` "`PrecedentIndex` embeds the train pool once per language subset and answers\n",
- `pipeline.ipynb:460` "print(\"generated\", len(answer_by_id), \"answers\")\n"
- `pipeline.ipynb:482` "answers = [answer_by_id.get(i, \"\") for i in order]\n",
- `pipeline.ipynb:486` "    submission[col] = answers\n",
- `pipeline_Hiển_Nguyễn.ipynb:10` "# 7th Place Solution — Health-QA (Zindi MSRH)\n",
- `pipeline_Hiển_Nguyễn.ipynb:153` "`PrecedentIndex` embeds the train pool once per language subset and answers\n",
- `pipeline_Hiển_Nguyễn.ipynb:490` "print(\"generated\", len(answer_by_id), \"answers\")\n"
- `pipeline_Hiển_Nguyễn.ipynb:516` "answers = [answer_by_id.get(i, \"\") for i in order]\n",
- `pipeline_Hiển_Nguyễn.ipynb:520` "    submission[col] = answers\n",
