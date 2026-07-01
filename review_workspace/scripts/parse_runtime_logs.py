#!/usr/bin/env python3
"""Parse returned GPU runtime logs and score outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from review_utils import iter_files, safe_read, write_json, write_text


PATTERNS = {
    "cuda_errors": re.compile(r"(cuda error|CUDA out of memory|CUBLAS|cuDNN|device-side assert)", re.IGNORECASE),
    "memory_errors": re.compile(r"(out of memory|oom|cannot allocate memory|killed)", re.IGNORECASE),
    "missing_model_errors": re.compile(r"(model.*not found|checkpoint.*not found|no such file.*model|repository not found)", re.IGNORECASE),
    "missing_package_errors": re.compile(r"(ModuleNotFoundError|No module named|ImportError)", re.IGNORECASE),
    "auth_errors": re.compile(r"(401|403|unauthorized|forbidden|gated repo|authentication|token)", re.IGNORECASE),
    "inference_complete": re.compile(r"(inference.*complete|saved.*submission|generated.*submission|\[done\])", re.IGNORECASE),
    "evaluation_complete": re.compile(r"(FINAL SCORE|weighted_score|score_report)", re.IGNORECASE),
    "gpu_info": re.compile(r"(NVIDIA|CUDA Version|Driver Version|MiB|GPU)", re.IGNORECASE),
    "duration": re.compile(r"(elapsed|wall[_ -]?time|runtime|duration).*?([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "prediction_path": re.compile(r"([A-Za-z0-9_./ -]+(?:submission|pred|output)[A-Za-z0-9_./ -]*\.csv)", re.IGNORECASE),
    "metric": re.compile(r"(rouge[_ -]?1|rouge[_ -]?l|llm[_ -]?judge|weighted|FINAL SCORE).*?([0-9]+\.[0-9]+)", re.IGNORECASE),
}


def parse_logs(team: str, logs_dir: Path) -> dict:
    files = [p for p in iter_files(logs_dir) if p.suffix.lower() in {".log", ".txt", ".json", ".csv", ".md", ".out"}]
    combined = []
    file_summaries = []
    score_reports = []

    for path in files:
        text = safe_read(path, max_chars=300_000)
        combined.append(f"\n# FILE {path}\n{text}")
        summary = {"path": str(path), "size_bytes": path.stat().st_size, "matches": {}}
        for key, regex in PATTERNS.items():
            found = regex.findall(text)
            if found:
                summary["matches"][key] = found[:20]
        file_summaries.append(summary)
        if path.name == "score_report.json":
            try:
                score_reports.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception as exc:  # noqa: BLE001
                score_reports.append({"read_error": f"{type(exc).__name__}: {exc}", "path": str(path)})

    text_all = "\n".join(combined)
    extracted = {key: PATTERNS[key].findall(text_all)[:50] for key in PATTERNS}

    status = {
        "environment_setup_succeeded": not bool(extracted["missing_package_errors"]) and not bool(extracted["auth_errors"]),
        "inference_completed": bool(extracted["inference_complete"]),
        "evaluation_completed": bool(extracted["evaluation_complete"] or score_reports),
        "cuda_errors_detected": bool(extracted["cuda_errors"]),
        "memory_errors_detected": bool(extracted["memory_errors"]),
        "missing_model_errors_detected": bool(extracted["missing_model_errors"]),
        "missing_package_errors_detected": bool(extracted["missing_package_errors"]),
        "authentication_errors_detected": bool(extracted["auth_errors"]),
    }

    weighted_score = None
    metric_scores = {}
    for report in score_reports:
        if isinstance(report, dict):
            if report.get("weighted_score") is not None:
                weighted_score = report["weighted_score"]
            if isinstance(report.get("metric_scores"), dict):
                metric_scores.update(report["metric_scores"])

    return {
        "team_id": team,
        "logs_or_results_folder": str(logs_dir.resolve()),
        "files_scanned": [str(p) for p in files],
        "file_summaries": file_summaries,
        "status": status,
        "extracted": {
            "gpu_info": extracted["gpu_info"][:20],
            "durations": extracted["duration"][:20],
            "prediction_paths": extracted["prediction_path"][:20],
            "metrics": extracted["metric"][:50],
            "cuda_errors": extracted["cuda_errors"][:20],
            "memory_errors": extracted["memory_errors"][:20],
            "missing_model_errors": extracted["missing_model_errors"][:20],
            "missing_package_errors": extracted["missing_package_errors"][:20],
            "authentication_errors": extracted["auth_errors"][:20],
        },
        "score_reports": score_reports,
        "metric_scores": metric_scores,
        "weighted_score": weighted_score,
        "notes": [
            "Status fields are regex-derived and should be confirmed against full logs.",
            "A successful environment setup status here only means no common setup error pattern was detected.",
        ],
    }


def to_markdown(result: dict) -> str:
    lines = [
        f"# Runtime Log Analysis - {result['team_id']}",
        "",
        f"- Logs/results folder: `{result['logs_or_results_folder']}`",
        f"- Files scanned: {len(result['files_scanned'])}",
        f"- Weighted score: {result['weighted_score']}",
        "",
        "## Status",
    ]
    for key, value in result["status"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Metric Scores")
    if result["metric_scores"]:
        for key, value in result["metric_scores"].items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- None parsed")
    lines.append("")
    lines.append("## Error Highlights")
    for key in ("cuda_errors", "memory_errors", "missing_model_errors", "missing_package_errors", "authentication_errors"):
        lines.append(f"### {key}")
        values = result["extracted"][key]
        if not values:
            lines.append("- None detected")
        else:
            for value in values[:10]:
                lines.append(f"- `{value}`")
    lines.append("")
    lines.append("## Prediction Paths")
    lines.extend(f"- `{item}`" for item in result["extracted"]["prediction_paths"] or ["None parsed"])
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {note}" for note in result["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", required=True)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = parse_logs(args.team, Path(args.logs).resolve())
    out = Path(args.out)
    write_json(out / "runtime_log_analysis.json", result)
    write_text(out / "runtime_log_analysis.md", to_markdown(result))
    print(json.dumps(result["status"], indent=2))


if __name__ == "__main__":
    main()
