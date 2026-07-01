# Leakage Scan - team_002_lananh

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#2 LanAnh`
- Leakage/rule concern detected: True
- Concern categories: id_to_answer_mapping, test_id_condition, external_service, large_mapping_files
- API calls detected by intake scan: True
- Internet calls detected by intake scan: True

## Suspicious Filenames
- `None detected`

## Large Mapping-Like Files
- `submission - Lan Anh.csv` size=4501353 bytes

## Pattern Hits
### solution_or_gold_file_reference
- None
### id_to_answer_mapping
- `final_submission/pipeline/batch_infer.py:15` _GPU_MEMORY_UTILIZATION = 0.85  # hardcoded for LanAnh runs
### test_id_condition
- `final_submission/LlamaFactory/src/llamafactory/chat/hf_engine.py:195` if key == "second_per_grid_ts":  # qwen2.5vl special case
- `final_submission/LlamaFactory/src/llamafactory/data/collator.py:187` if "second_per_grid_ts" in mm_inputs:  # for qwen2vl
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:286` if not is_valid_image(frame) and not isinstance(frame, dict) and not os.path.exists(frame):
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:1229` if "valid_image_nums_ls" in kwargs:
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:1260` if "valid_audio_nums_ls" in kwargs:
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:1937` if not is_valid_image(frame) and not isinstance(frame, dict) and not os.path.exists(frame):
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:2200` if "second_per_grid_ts" in processor.model_input_names:
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:2352` if "second_per_grid_ts" in processor.model_input_names:
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:2382` num_frames = video_grid_thw[0][0] if len(video_grid_thw) > 0 else 0  # hard code for now
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:2494` num_frames = video_grid_thw[0][0] if len(video_grid_thw) > 0 else 0  # hard code for now
- `final_submission/LlamaFactory/src/llamafactory/model/model_utils/embedding.py:200` valid_token_ids = [tid for tid in token_ids if tid not in new_id_set and 0 <= tid < vocab_size]
- `final_submission/LlamaFactory/src/llamafactory/model/model_utils/embedding.py:202` if len(valid_token_ids) == 0:
- `final_submission/LlamaFactory/src/llamafactory/train/kto/trainer.py:167` if "image_grid_thw" in batch:
- `final_submission/LlamaFactory/src/llamafactory/train/trainer_utils.py:231` if id(param) not in id_galore_params:
- `final_submission/LlamaFactory/src/llamafactory/train/trainer_utils.py:322` if id(param) not in id_apollo_params:
- `final_submission/LlamaFactory/src/llamafactory/train/trainer_utils.py:666` if not valid_mask.any():
- `final_submission/LlamaFactory/src/llamafactory/train/trainer_utils.py:799` if not valid_mask.any():
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/model_plugins/kernels/ops/mlp/triton_grouped_gemm.py:89` if pid_m * BLOCK_M >= m_size:
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/model_plugins/kernels/ops/mlp/triton_grouped_gemm.py:304` if pid_m >= M:
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/model_plugins/kernels/ops/mlp/triton_grouped_gemm.py:371` if pid_m >= M:
- `final_submission/LlamaFactory/src/llamafactory/v1/trainers/rm_trainer.py:143` if not torch.any(valid_pair_mask):
- `final_submission/pipeline/batch_infer.py:80` ans = predictions.get(row["ID"], "")
- `final_submission/pipeline/consensus.py:87` table[stem] = {row["ID"]: str(row[target_col]) for row in reader}
- `final_submission/pipeline/consensus.py:117` rid = row["ID"]
- `final_submission/pipeline/consensus.py:128` payload = {"ID": row["ID"]}
- `final_submission/pipeline/demo_prep.py:41` sim[i, ps["ID"].eq(qrow["ID"]).to_numpy()] = -np.inf
- `final_submission/pipeline/demo_prep.py:43` out[qrow["ID"]] = [
- `final_submission/pipeline/retrieve.py:72` sim[i, ps["ID"].eq(qrow["ID"]).to_numpy()] = -np.inf
- `final_submission/pipeline/retrieve.py:75` result[qrow["ID"]] = [str(ps.iloc[int(j)]["output"]) for j in top[i]]
### private_leaderboard_language
- None
### external_service
- `README - Lan Anh.md:60` together with `LlamaFactory/configs/lananh/ds_z3_config.json` (the DeepSpeed
- `final_submission/LlamaFactory/examples/README.md:213` #### Launch OpenAI-style API
- `final_submission/LlamaFactory/examples/README_zh.md:213` #### 启动 OpenAI 风格 API
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:79` api_key = os.getenv("API_KEY")
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:82` async def verify_api_key(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(security)]):
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:83` if api_key and (auth is None or auth.credentials != api_key):
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:90` dependencies=[Depends(verify_api_key)],
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:100` dependencies=[Depends(verify_api_key)],
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:116` dependencies=[Depends(verify_api_key)],
- `final_submission/LlamaFactory/src/llamafactory/data/converter.py:231` class OpenAIDatasetConverter(DatasetConverter):
- `final_submission/LlamaFactory/src/llamafactory/data/converter.py:373` "openai": OpenAIDatasetConverter,
- `final_submission/LlamaFactory/src/llamafactory/data/parser.py:33` formatting: Literal["alpaca", "sharegpt", "openai"] = "alpaca"
- `final_submission/LlamaFactory/src/llamafactory/data/template.py:759` name="cohere",
- `final_submission/LlamaFactory/src/llamafactory/data/template.py:1199` default_system="You are ChatGPT, a large language model trained by OpenAI.",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:191` DownloadSource.DEFAULT: "CohereForAI/aya-23-8B",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:194` DownloadSource.DEFAULT: "CohereForAI/aya-23-35B",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:197` template="cohere",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:330` DownloadSource.DEFAULT: "CohereForAI/c4ai-command-r-v01",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:334` DownloadSource.DEFAULT: "CohereForAI/c4ai-command-r-plus",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:338` DownloadSource.DEFAULT: "CohereForAI/c4ai-command-r-v01-4bit",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:342` DownloadSource.DEFAULT: "CohereForAI/c4ai-command-r-plus-4bit",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:345` template="cohere",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1030` DownloadSource.DEFAULT: "openai-community/gpt2",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1034` DownloadSource.DEFAULT: "openai-community/gpt2-medium",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1038` DownloadSource.DEFAULT: "openai-community/gpt2-large",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1042` DownloadSource.DEFAULT: "openai-community/gpt2-xl",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1052` DownloadSource.DEFAULT: "openai/gpt-oss-20b",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1053` DownloadSource.MODELSCOPE: "openai/gpt-oss-20b",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1056` DownloadSource.DEFAULT: "openai/gpt-oss-120b",
- `final_submission/LlamaFactory/src/llamafactory/extras/constants.py:1057` DownloadSource.MODELSCOPE: "openai/gpt-oss-120b",
### unknown_download
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:131` image_stream = requests.get(image_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:144` video_stream = requests.get(video_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:157` audio_stream = requests.get(audio_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/chat/sglang_engine.py:118` response = requests.get(f"{self.base_url}/get_model_info", timeout=5)
- `final_submission/LlamaFactory/src/llamafactory/data/parser.py:20` from huggingface_hub import hf_hub_download
- `final_submission/LlamaFactory/src/llamafactory/data/parser.py:104` config_path = hf_hub_download(repo_id=dataset_dir[7:], filename=DATA_CONFIG, repo_type="dataset")
- `final_submission/LlamaFactory/src/llamafactory/extras/misc.py:300` from modelscope import snapshot_download  # type: ignore
- `final_submission/LlamaFactory/src/llamafactory/extras/misc.py:309` model_path = snapshot_download(
- `final_submission/LlamaFactory/src/llamafactory/extras/misc.py:319` from openmind.utils.hub import snapshot_download  # type: ignore
- `final_submission/LlamaFactory/src/llamafactory/extras/misc.py:322` model_path = snapshot_download(
- `final_submission/LlamaFactory/src/llamafactory/v1/core/data_engine.py:40` from huggingface_hub import hf_hub_download
- `final_submission/LlamaFactory/src/llamafactory/v1/core/data_engine.py:75` filepath = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/trainer_plugins/distributed/fsdp2.py:573` from huggingface_hub import snapshot_download
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/trainer_plugins/distributed/fsdp2.py:586` local_dir = snapshot_download(
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/trainer_plugins/distributed/fsdp2.py:604` local_dir = snapshot_download(
- `final_submission/LlamaFactory/src/llamafactory/v1/plugins/trainer_plugins/distributed/fsdp2.py:621` local_dir = snapshot_download(

## Notes
- This is a static scan. Hits require manual review before any rule conclusion.
- References to public model downloads are not automatically violations.
