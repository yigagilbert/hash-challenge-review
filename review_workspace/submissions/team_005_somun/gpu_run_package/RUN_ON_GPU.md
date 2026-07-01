# GPU Run Package - team_005_somun

- Original submission folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun`
- Official/evaluation assets folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Hardware estimate: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
- GPU required likely: True
- CPU fallback detected: False

## Environment Setup Commands
```bash
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r 'requirements-train - Ngọc Phạm.txt'
  python -m pip install -r submission_0.72/requirements-agg.txt
  python -m pip install -r submission_0.72/requirements-serve.txt
```

## Inference Command
```bash
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python generate_rag_datasets.py --train-csv data/Train.csv --test-csv data/Test.csv --val-csv data/Val.csv --n-shots 5 --out-dir out
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_14b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_14b_k5
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_32b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_32b_k5
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen35_27b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen35_27b_k5
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_14b_k5.yaml --adapters-root out/adapters/qwen3_14b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_32b_k5.yaml --adapters-root out/adapters/qwen3_32b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds
cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen35_27b_k5.yaml --adapters-root out/adapters/qwen35_27b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds
cd submission_0.72 && python vote_exps.py --preds out/preds/*.csv --out submission.csv
```

## Evaluation Command
```bash
cd review_workspace/submissions/team_005_somun/gpu_run_package
chmod +x run_inference.sh run_evaluation.sh
./run_inference.sh
PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh
```

## Files To Return For Review
- `logs/environment_setup.log`
- `logs/inference.log`
- `logs/evaluation.log`
- Generated prediction CSV(s)
- `reports/score_report.json` and `reports/score_report.md` if evaluation runs

## Unresolved Assumptions
- Official `Train.csv`, `Val.csv`, `Test.csv`, `SampleSubmission.csv`, and private reference/gold file are not present locally unless you provide them.
- Generated output path may need to be adjusted per participant code.
- Do not manually change prompts, model paths, seeds, or generation settings unless the change is documented in returned logs.
- Model artifacts appear to be downloaded or trained rather than submitted as local checkpoints.
