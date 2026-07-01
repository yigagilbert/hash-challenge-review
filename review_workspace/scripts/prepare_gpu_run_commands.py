#!/usr/bin/env python3
"""Generate per-team GPU run packages."""

from __future__ import annotations

import argparse
from pathlib import Path

from review_utils import (
    ensure_dir,
    estimate_hardware,
    infer_run_command,
    infer_run_commands,
    infer_setup_commands,
    scan_submission,
    shell_quote,
    write_text,
)


def run_inference_script(scan: dict, official: Path, script_dir: Path) -> str:
    setup_cmds = infer_setup_commands(scan)
    run_cmds = infer_run_commands(scan)
    subdir = Path(scan["original_path"]).resolve()
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f'SUBMISSION_DIR="${{SUBMISSION_DIR:-{subdir}}}"',
        f'OFFICIAL_DIR="${{OFFICIAL_DIR:-{official.resolve()}}}"',
        f'RUN_DIR="${{RUN_DIR:-{script_dir.parent / "reviewer_run"}}}"',
        f'OUTPUT_DIR="${{OUTPUT_DIR:-{script_dir.parent / "outputs"}}}"',
        f'LOG_DIR="${{LOG_DIR:-{script_dir.parent / "logs"}}}"',
        'mkdir -p "$RUN_DIR" "$OUTPUT_DIR" "$LOG_DIR"',
        'cd "$SUBMISSION_DIR"',
        "",
        'echo "[environment] $(date -u)" | tee "$LOG_DIR/environment_setup.log"',
        'python --version 2>&1 | tee -a "$LOG_DIR/environment_setup.log"',
        'nvidia-smi 2>&1 | tee -a "$LOG_DIR/environment_setup.log" || true',
        "",
        "# Environment setup inferred from submitted files.",
    ]
    for cmd in setup_cmds:
        lines.append(f"{cmd} 2>&1 | tee -a \"$LOG_DIR/environment_setup.log\"")
    lines.extend(
        [
            "",
            "# Inference commands inferred from static scan.",
            "run_step() {",
            "  echo \"+ $*\" | tee -a \"$LOG_DIR/inference_command.txt\"",
            "  bash -lc \"$*\" 2>&1 | tee -a \"$LOG_DIR/inference.log\"",
            "}",
            "",
        ]
    )
    for cmd in run_cmds:
        lines.append(f"run_step {shell_quote(cmd)}")
    lines.extend(
        [
            "",
            'echo "[done] inspect $OUTPUT_DIR and submission folder for generated CSVs" | tee -a "$LOG_DIR/inference.log"',
        ]
    )
    return "\n".join(lines)


def run_evaluation_script(scan: dict, official: Path, script_dir: Path) -> str:
    wrapper = Path(__file__).resolve().parent / "run_official_evaluation_wrapper.py"
    default_pred = script_dir.parent / "outputs" / "generated_submission.csv"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f'OFFICIAL_DIR="${{OFFICIAL_DIR:-{official.resolve()}}}"',
        f'PREDICTION_FILE="${{PREDICTION_FILE:-{default_pred}}}"',
        'GOLD_FILE="${GOLD_FILE:-}"',
        f'REPORT_DIR="${{REPORT_DIR:-{script_dir.parent / "reports"}}}"',
        f'LOG_DIR="${{LOG_DIR:-{script_dir.parent / "logs"}}}"',
        'mkdir -p "$REPORT_DIR" "$LOG_DIR"',
        "",
        'if [[ ! -f "$PREDICTION_FILE" ]]; then',
        '  echo "Prediction file not found: $PREDICTION_FILE" | tee "$LOG_DIR/evaluation.log"',
        "  exit 2",
        "fi",
        'if [[ -z "$GOLD_FILE" ]]; then',
        '  echo "GOLD_FILE is required for score reproduction. Set it to the official reference CSV." | tee "$LOG_DIR/evaluation.log"',
        "  exit 2",
        "fi",
        "",
        f"python {shell_quote(wrapper)} --pred \"$PREDICTION_FILE\" --gold \"$GOLD_FILE\" --official \"$OFFICIAL_DIR\" --out \"$REPORT_DIR\" 2>&1 | tee \"$LOG_DIR/evaluation.log\"",
    ]
    return "\n".join(lines)


def run_md(scan: dict, official: Path, script_dir: Path) -> str:
    setup = "\n".join(f"  {cmd}" for cmd in infer_setup_commands(scan))
    run_cmd = "\n".join(infer_run_commands(scan))
    lines = [
        f"# GPU Run Package - {scan['team_id']}",
        "",
        f"- Original submission folder: `{scan['original_path']}`",
        f"- Official/evaluation assets folder: `{official.resolve()}`",
        f"- Detected submission type: `{scan['submission_type']}`",
        f"- Hardware estimate: {estimate_hardware(scan)}",
        f"- GPU required likely: {scan['gpu_required_likely']}",
        f"- CPU fallback detected: {scan['cpu_fallback_detected']}",
        "",
        "## Environment Setup Commands",
        "```bash",
        setup,
        "```",
        "",
        "## Inference Command",
        "```bash",
        run_cmd,
        "```",
        "",
        "## Evaluation Command",
        "```bash",
        f"cd {shell_quote(script_dir)}",
        "chmod +x run_inference.sh run_evaluation.sh",
        "./run_inference.sh",
        "PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh",
        "```",
        "",
        "## Files To Return For Review",
        "- `logs/environment_setup.log`",
        "- `logs/inference.log`",
        "- `logs/evaluation.log`",
        "- Generated prediction CSV(s)",
        "- `reports/score_report.json` and `reports/score_report.md` if evaluation runs",
        "",
        "## Unresolved Assumptions",
        "- Official `Train.csv`, `Val.csv`, `Test.csv`, `SampleSubmission.csv`, and private reference/gold file are not present locally unless you provide them.",
        "- Generated output path may need to be adjusted per participant code.",
        "- Do not manually change prompts, model paths, seeds, or generation settings unless the change is documented in returned logs.",
    ]
    if not scan["entrypoint_candidates"]:
        lines.append("- No clear script entry point was detected; inspect notebooks/docs before running.")
    if scan["model_references"] and not scan["categories"]["model_files"]:
        lines.append("- Model artifacts appear to be downloaded or trained rather than submitted as local checkpoints.")
    return "\n".join(lines)


def expected_outputs_md(scan: dict) -> str:
    lines = [
        f"# Expected Outputs - {scan['team_id']}",
        "",
        "Expected after inference:",
        "- A CSV submission with columns compatible with `ID,TargetRLF1,TargetR1F1,TargetLLM` or the official sample schema.",
        "- `logs/inference.log` containing full stdout/stderr.",
        "- Any model download/cache errors or CUDA errors preserved in the log.",
        "",
        "Expected after evaluation:",
        "- `reports/score_report.json`",
        "- `reports/score_report.md`",
        "- `logs/evaluation.log`",
        "",
        "Return these files to Codex for runtime evidence analysis.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True)
    parser.add_argument("--official", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    scan = scan_submission(Path(args.submission).resolve())
    official = Path(args.official).resolve()
    out = Path(args.out)
    ensure_dir(out)
    write_text(out / "RUN_ON_GPU.md", run_md(scan, official, out))
    write_text(out / "run_inference.sh", run_inference_script(scan, official, out))
    write_text(out / "run_evaluation.sh", run_evaluation_script(scan, official, out))
    write_text(out / "expected_outputs.md", expected_outputs_md(scan))
    (out / "run_inference.sh").chmod(0o755)
    (out / "run_evaluation.sh").chmod(0o755)
    print(f"{scan['team_id']} gpu_run_package={out}")


if __name__ == "__main__":
    main()
