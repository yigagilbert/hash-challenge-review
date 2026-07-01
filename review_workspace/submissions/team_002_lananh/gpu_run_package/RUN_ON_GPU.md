# GPU Run Package - team_002_lananh

- Original submission folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#2 LanAnh`
- Official/evaluation assets folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Hardware estimate: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
- GPU required likely: True
- CPU fallback detected: True

## Environment Setup Commands
```bash
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -e .
```

## Inference Command
```bash
bash final_submission/runners/stage1_prepare_data.sh
bash final_submission/runners/stage2_train_all.sh
bash final_submission/runners/stage3_infer_all.sh
bash final_submission/runners/stage4_consensus.sh
```

## Evaluation Command
```bash
cd review_workspace/submissions/team_002_lananh/gpu_run_package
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
