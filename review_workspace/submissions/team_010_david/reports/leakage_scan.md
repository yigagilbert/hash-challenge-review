# Leakage Scan - team_010_david

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#10 David`
- Leakage/rule concern detected: True
- Concern categories: solution_or_gold_file_reference, test_id_condition, external_service, large_mapping_files
- API calls detected by intake scan: True
- Internet calls detected by intake scan: True

## Suspicious Filenames
- `None detected`

## Large Mapping-Like Files
- `submission_v23_judgecol - David L.csv` size=4635142 bytes

## Pattern Hits
### solution_or_gold_file_reference
- `submission - David L/scripts/exp_judge_select2.py:6` scores from phase B1 (judge_samples_b1_gold.csv) on the same questions.
- `submission - David L/scripts/exp_judge_select2.py:48` b1 = pd.read_csv(OUT / "judge_samples_b1_gold.csv")  # ID,subset,sample_idx,text,judge,judge_norm,...
### id_to_answer_mapping
- None
### test_id_condition
- `submission - David L/scripts/build_hash_family_augmentation.py:182` if neighbor_id and neighbor_id in id_to_row:
- `submission - David L/scripts/build_v13.py:28` v12.loc[mask, col] = v12.loc[mask, "ID"].map(pred_map)
- `submission - David L/scripts/build_v14_judgecol.py:61` qs = [str(test.loc[i, "input"]) for i in sids]
- `submission - David L/scripts/build_v14_judgecol.py:78` q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
- `submission - David L/scripts/build_v14_judgecol.py:98` newllm = v13.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v15.py:30` v12.loc[mask, col] = v12.loc[mask, "ID"].map(pred_map)
- `submission - David L/scripts/build_v15_judgecol.py:61` qs = [str(test.loc[i, "input"]) for i in sids]
- `submission - David L/scripts/build_v15_judgecol.py:78` q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
- `submission - David L/scripts/build_v15_judgecol.py:98` newllm = base.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v16.py:30` before = base.loc[mask].set_index("ID")["TargetRLF1"]
- `submission - David L/scripts/build_v16.py:34` base.loc[mask, col] = base.loc[mask, "ID"].map(pred_map)
- `submission - David L/scripts/build_v17.py:76` before = base.loc[mask].set_index("ID")["TargetRLF1"]
- `submission - David L/scripts/build_v17.py:79` base.loc[mask, col] = base.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v17_judgecol.py:65` qs = [str(test.loc[i, "input"]) for i in sids]
- `submission - David L/scripts/build_v17_judgecol.py:82` q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
- `submission - David L/scripts/build_v17_judgecol.py:102` newllm = base.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v18.py:31` before = base.loc[mask].set_index("ID")["TargetLLM"].astype(str)
- `submission - David L/scripts/build_v18.py:32` base.loc[mask, "TargetLLM"] = base.loc[mask, "ID"].map(sel_map)
- `submission - David L/scripts/build_v18.py:33` after = base.loc[mask].set_index("ID")["TargetLLM"].astype(str)
- `submission - David L/scripts/build_v19.py:24` before = base.loc[mask].set_index("ID")["TargetRLF1"].astype(str)
- `submission - David L/scripts/build_v19.py:27` base.loc[mask, col] = base.loc[mask, "ID"].map(pmap)
- `submission - David L/scripts/build_v20.py:26` before = base.loc[mask].set_index("ID")["TargetRLF1"].astype(str)
- `submission - David L/scripts/build_v20.py:29` base.loc[mask, col] = base.loc[mask, "ID"].map(pmap)
- `submission - David L/scripts/build_v20.py:37` bd = test.loc[chg_ids, "subset"].value_counts().to_dict()
- `submission - David L/scripts/build_v21.py:76` before = base.loc[mask].set_index("ID")["TargetRLF1"]
- `submission - David L/scripts/build_v21.py:79` base.loc[mask, col] = base.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v21_judgecol.py:63` qs = [str(test.loc[i, "input"]) for i in sids]
- `submission - David L/scripts/build_v21_judgecol.py:80` q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
- `submission - David L/scripts/build_v21_judgecol.py:100` newllm = base.loc[mask, "ID"].map(picks)
- `submission - David L/scripts/build_v23.py:77` before = base.loc[mask].set_index("ID")["TargetRLF1"]
### private_leaderboard_language
- None
### external_service
- `submission - David L/reproduce.sh:89` #   train-only (n=16 decode). Together they form v23's 4-way cross-base pool.
- `submission - David L/scripts/aya101_feas.py:12` tok=AutoTokenizer.from_pretrained("CohereLabs/aya-101")
- `submission - David L/scripts/aya101_feas.py:13` t0=time.time(); m=AutoModelForSeq2SeqLM.from_pretrained("CohereLabs/aya-101",quantization_config=bnb,device_map="cuda"); print(f"load {time.time()-t0:.0f}s")
- `submission - David L/scripts/compute_bpe_budget.py:22` tok = AutoTokenizer.from_pretrained("CohereLabs/aya-expanse-8b")
- `submission - David L/scripts/eval_aya101_aka.py:26` MODEL = "CohereLabs/aya-101"
- `submission - David L/scripts/exp_aya101_aka.py:47` tok = AutoTokenizer.from_pretrained("CohereLabs/aya-101")
- `submission - David L/scripts/exp_aya101_aka.py:49` "CohereLabs/aya-101", torch_dtype=torch.bfloat16, device_map="cuda")
- `submission - David L/scripts/exp_mbr_decode.py:116` use_lora = args.lora != "none"  # "none" -> args.model is a pre-merged model (e.g. Aya: vLLM Cohere2+LoRA is broken)
- `submission - David L/scripts/infer.py:61` p.add_argument("--base", default="CohereLabs/aya-expanse-8b")
- `submission - David L/scripts/infer_rag.py:51` p.add_argument("--base", default="CohereLabs/aya-expanse-8b")
- `submission - David L/scripts/merge_lora.py:2` vLLM's LoRA path is broken for the architecture, e.g. Cohere2/Aya)."""
- `submission - David L/scripts/retrieval_length_aware.py:82` tok = AutoTokenizer.from_pretrained("CohereLabs/aya-expanse-8b")
- `submission - David L/scripts/train_aya101_aka.py:28` MODEL = "CohereLabs/aya-101"
- `submission - David L/scripts/train_qlora.py:39` p.add_argument("--model", default="CohereLabs/aya-expanse-8b")
### unknown_download
- None

## Notes
- This is a static scan. Hits require manual review before any rule conclusion.
- References to public model downloads are not automatically violations.
