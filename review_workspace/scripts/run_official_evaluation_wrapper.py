#!/usr/bin/env python3
"""Transparent wrapper around the local official evaluation scripts."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from review_utils import ensure_dir, write_json, write_text


FINAL_SCORE_RE = re.compile(r"FINAL SCORE:\s*([0-9.]+)", re.IGNORECASE)


def run_metric(name: str, command: list[str], cwd: Path) -> dict:
    start = time.time()
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            text=True,
            capture_output=True,
            check=False,
        )
        stdout = proc.stdout
        stderr = proc.stderr
        match = FINAL_SCORE_RE.search(stdout + "\n" + stderr)
        score = float(match.group(1)) if match else None
        return {
            "metric": name,
            "command": command,
            "return_code": proc.returncode,
            "elapsed_seconds": time.time() - start,
            "score": score,
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "metric": name,
            "command": command,
            "return_code": -1,
            "elapsed_seconds": time.time() - start,
            "score": None,
            "stdout_tail": "",
            "stderr_tail": f"{type(exc).__name__}: {exc}",
        }


def find_script(official: Path, pattern: str) -> Path | None:
    matches = sorted(official.rglob(pattern))
    return matches[0] if matches else None


def to_markdown(report: dict) -> str:
    lines = [
        "# Official Evaluation Wrapper Report",
        "",
        f"- Prediction file: `{report['prediction_file']}`",
        f"- Gold/reference file: `{report['gold_file']}`",
        f"- Official folder: `{report['official_folder']}`",
        f"- Weighted score available: {report['weighted_score'] is not None}",
        f"- Weighted score: {report['weighted_score']}",
        "",
        "## Metric Runs",
    ]
    for metric in report["metric_results"]:
        lines.extend(
            [
                f"### {metric['metric']}",
                f"- Return code: {metric['return_code']}",
                f"- Score: {metric['score']}",
                f"- Elapsed seconds: {metric['elapsed_seconds']:.2f}",
                f"- Command: `{' '.join(metric['command'])}`",
            ]
        )
        if metric["return_code"] != 0:
            lines.append("- Error tail:")
            lines.append("```text")
            lines.append(metric["stderr_tail"] or metric["stdout_tail"])
            lines.append("```")
    lines.extend(["", "## Notes"])
    lines.extend(f"- {note}" for note in report["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--official", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--env", help=".env file for LLM judge API key")
    parser.add_argument("--run-afrolm", action="store_true", help="Also run local AfroLM/BERTScore script")
    args = parser.parse_args()

    pred = Path(args.pred).resolve()
    gold = Path(args.gold).resolve()
    official = Path(args.official).resolve()
    out = Path(args.out)
    ensure_dir(out)

    metric_results = []
    notes = [
        "This wrapper calls local evaluation scripts without modifying them.",
        "LLM-as-a-Judge requires an OpenAI API key .env file and may incur API cost; it is skipped unless --env is provided.",
    ]

    if not pred.exists():
        raise SystemExit(f"Prediction file not found: {pred}")
    if not gold.exists():
        raise SystemExit(f"Gold/reference file not found: {gold}")

    metric_scripts = [
        ("rouge_1_f1", find_script(official, "rouge_1_f1*.py"), [str(gold), str(pred)]),
        ("rouge_l_f1", find_script(official, "rouge_l_f1*.py"), [str(gold), str(pred)]),
    ]
    if args.env:
        metric_scripts.append(
            ("llm_judge", find_script(official, "afrollm_judge*.py"), [str(gold), str(pred), str(Path(args.env).resolve())])
        )
    if args.run_afrolm:
        metric_scripts.append(("afrolm_bertscore", find_script(official, "afrolm_bertscore*.py"), [str(gold), str(pred)]))

    for name, script, extra_args in metric_scripts:
        if not script:
            metric_results.append(
                {
                    "metric": name,
                    "command": [],
                    "return_code": -1,
                    "elapsed_seconds": 0.0,
                    "score": None,
                    "stdout_tail": "",
                    "stderr_tail": "Metric script not found.",
                }
            )
            continue
        command = [sys.executable, str(script)] + extra_args
        metric_results.append(run_metric(name, command, official))

    scores = {item["metric"]: item["score"] for item in metric_results}
    weighted_score = None
    if all(scores.get(key) is not None for key in ("rouge_1_f1", "rouge_l_f1", "llm_judge")):
        weighted_score = (
            0.37 * float(scores["rouge_1_f1"])
            + 0.37 * float(scores["rouge_l_f1"])
            + 0.26 * float(scores["llm_judge"])
        )
    elif scores.get("llm_judge") is None:
        notes.append("Weighted challenge score not computed because LLM-as-a-Judge was not run.")

    report = {
        "prediction_file": str(pred),
        "gold_file": str(gold),
        "official_folder": str(official),
        "metric_results": metric_results,
        "metric_scores": scores,
        "weighted_score": weighted_score,
        "weights": {"rouge_1_f1": 0.37, "rouge_l_f1": 0.37, "llm_judge": 0.26},
        "notes": notes,
    }
    write_json(out / "score_report.json", report)
    write_text(out / "score_report.md", to_markdown(report))
    print(json.dumps({"weighted_score": weighted_score, "metric_scores": scores}, indent=2))


if __name__ == "__main__":
    main()
