# Dependency Audit - team_010_david

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#10 David`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- GPU required likely: True
- CPU fallback detected: False

## Dependency Files
- `requirements - David L.txt`

## Model Files
- `None detected`

## Model References
- `0.347/0.422`
- `0.41/0.51`
- `0.5/0.5`
- `0.682/0.6076`
- `10.7910/DVN`
- `110/374`
- `187/744`
- `ADAPTER/adapter_config.json`
- `Aka/Eng_Gha`
- `Aka_Gha/Lug_Uga`
- `Akan/Luganda`
- `Akan/Twi-capable`
- `Amharic/Akan`
- `BAAI/bge-m3`
- `BAAI/bge-reranker-v2-m3`
- `CPU/disk`
- `Cohere2/Aya`
- `CohereLabs/aya-101`
- `CohereLabs/aya-expanse-8b`
- `Davlan/afro-xlmr-large-76L`
- `Documents/multilingual-health-question-answering`
- `Eng_Gha/Eng_Eth`
- `Eng_Ken/Lug_Uga`
- `Eng_Ken/Uga`
- `Eng_Uga/Eng_Ken`
- `L/adapters`
- `L/emb_cache`
- `L/log_v25_build.txt`
- `L/log_v25_gemma_gen.txt`
- `L/log_v25_gemma_train.txt`
- `L/log_v25_judgecol.txt`
- `L/log_v25_mistral_gen.txt`
- `L/log_v25_mistral_train.txt`
- `L/log_v25_qwen3_gen.txt`
- `L/log_v25_qwen3_train.txt`
- `L/log_v25_step0.txt`
- `L/reproduce.sh`
- `L/scripts`
- `L/sft_data`
- `LaTeX/mermaid`
- `Luganda/Swahili`
- `MOTHER/mother_qa_pairs.json`
- `Mozilla/5.0`
- `Qwen/Gemma`
- `Qwen/Qwen2.5-14B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen3-14B`
- `Qwen3/Gemma`
- `R/X`
- `R1/RL`
- `RL/2`
- `Retrieval/embedding`
- `STI/HIV`
- `Testing/debugging`
- `Train/Val`
- `U/A`
- `Val/Test`
- `access/datafile`
- `aya_expanse_8b_qlora_v1/final`
- `base/judge`
- `bin/bash`
- `bonadossou/afrolm_active_learning`
- `build_v15/_v17`
- `clustered/duplicated`
- `conda/MKL`
- `dataverse.harvard.edu/api`
- `deep/ambiguous`
- `dev/null`
- `download.pytorch.org/whl`
- `dropna/empty`
- `emb_cache/blend_scores_test_`
- `eta/60`
- `folds/seed`
- `gemma3_12b_qlora_rag/final`
- `gemma3_12b_qlora_rag_final/final`
- `gen/sel`
- `home/davidlow`
- `in/out`
- `input/output`
- `intfloat/multilingual-e5-large`

## Parsed Findings
### `requirements - David L.txt`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0

## Notes
- Public Hugging Face model references are acceptable only if accessible without private credentials.
- Unpinned packages reduce reproducibility but are not alone a rule violation.
- External API references require manual rule review because the challenge disallows paid services/free trials requiring a credit card.
