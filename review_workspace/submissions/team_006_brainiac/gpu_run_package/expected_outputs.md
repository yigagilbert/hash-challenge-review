# Expected Outputs - team_006_brainiac

Expected after inference:
- A CSV submission with columns compatible with `ID,TargetRLF1,TargetR1F1,TargetLLM` or the official sample schema.
- `logs/inference.log` containing full stdout/stderr.
- Any model download/cache errors or CUDA errors preserved in the log.

Expected after evaluation:
- `reports/score_report.json`
- `reports/score_report.md`
- `logs/evaluation.log`

Return these files to Codex for runtime evidence analysis.
