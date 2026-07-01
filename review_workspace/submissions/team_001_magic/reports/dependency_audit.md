# Dependency Audit - team_001_magic

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
- GPU required likely: True
- CPU fallback detected: False

## Dependency Files
- `None detected`

## Model Files
- `None detected`

## Model References
- `3/4`
- `5/K`
- `6144/8192`
- `8/GPU`
- `ADAPTER/adapter_model.safetensors`
- `Akan/Amharic`
- `CSV/JSONL`
- `HUB/Qwen3-32B`
- `HUB/Qwen3.5-27B`
- `HUB/Qwen3.6-27B`
- `HUB_ROOT/Qwen3-32B`
- `HUB_ROOT/Qwen3.5-27B`
- `HUB_ROOT/Qwen3.6-27B`
- `LF/data`
- `Luganda/Swahili`
- `Magic_submission/LF`
- `Magic_submission/README.md`
- `Magic_submission/candidate_csvs`
- `Magic_submission/checkpoints`
- `Magic_submission/checkpoints_trained`
- `Magic_submission/configs`
- `Magic_submission/data`
- `Magic_submission/data_builders`
- `Magic_submission/docs`
- `Magic_submission/environment.md`
- `Magic_submission/go.csv`
- `Magic_submission/hf_cache`
- `Magic_submission/hub`
- `Magic_submission/requirements`
- `Magic_submission/scripts`
- `Magic_submission/training_logs`
- `McGill-NLP/AfriE5-Large-instruct`
- `OUT_DIR/final_predictions.jsonl`
- `Q3.5/3.6-27B`
- `Q3.5/Q3-32B`
- `Q3.5/Q3.6`
- `Qwen/Qwen3-32B`
- `Qwen/Qwen3.5-27B`
- `Qwen/Qwen3.6-27B`
- `Qwen3.5-27B-5fewshots-bs64-3eps-v8prompt-ckpt-1500/predictions.jsonl`
- `Qwen3.5/3.6`
- `Qwen3.5/6`
- `Qwen3.5/Qwen3.6`
- `RL/RLHF`
- `ROOT/LF`
- `ROOT/_predict_workdir`
- `ROOT/candidate_csvs`
- `ROOT/checkpoints`
- `ROOT/hub`
- `ROOT/scripts`
- `ROOT/training_logs`
- `STI/HIV`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k3.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k4.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k5_v8.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7.json`
- `TEST_DIR/msrh_rag_test_k3_AfriE5_TV_fewshot_k7_v8.json`
- `Test/SampleSubmission`
- `Train/Val`
- `WORK/predictions.jsonl`
- `bin/bash`
- `ck-1200/1100`
- `configs/ds_z3_config.json`
- `data/SampleSubmission.csv`
- `data/Test.csv`
- `data/Train.csv`
- `data/Val.csv`
- `data/msrh_rag_test_k3_AfriE5_TV`
- `data/msrh_rag_test_k3_AfriE5_TV.json`
- `data/msrh_rag_test_k3_AfriE5_TV_fewshot_k5_v8.json`
- `data_builders/build_afrie5_k5.py`
- `data_builders/build_fewshot_`
- `data_builders/build_fewshot_test`
- `data_builders/build_fewshot_test.py`
- `data_builders/build_fewshot_test_k4.py`
- `data_builders/build_fewshot_test_k5.py`
- `data_builders/build_fewshot_test_k7.py`
- `data_builders/build_fewshot_train.py`

## Parsed Findings
- No dependency files parsed.

## Notes
- Public Hugging Face model references are acceptable only if accessible without private credentials.
- Unpinned packages reduce reproducibility but are not alone a rule violation.
- External API references require manual rule review because the challenge disallows paid services/free trials requiring a credit card.
