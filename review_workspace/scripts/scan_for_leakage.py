#!/usr/bin/env python3
"""Static leakage and rule-compliance scan for a submission folder."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from review_utils import (
    SUSPICIOUS_NAME_RE,
    iter_files,
    rel,
    safe_read,
    scan_submission,
    write_json,
    write_text,
)


LEAKAGE_PATTERNS = {
    "solution_or_gold_file_reference": re.compile(
        r"(solution\.csv|gold\.csv|private\.csv|labels?\.csv|answers?\.csv|ground[_-]?truth|answer_key)",
        re.IGNORECASE,
    ),
    "id_to_answer_mapping": re.compile(
        r"(id_to_answer|answer_map|answers_by_id|predictions_by_id|manual_answers|hardcoded)",
        re.IGNORECASE,
    ),
    "test_id_condition": re.compile(
        r"(if\s+.*ID_|case\s+.*ID_|row\[['\"]ID['\"]\]|\.loc\[.*ID|isin\(.*ID_)",
        re.IGNORECASE,
    ),
    "private_leaderboard_language": re.compile(
        r"(private leaderboard|public leaderboard|leaderboard probing|manual patch|hand.?tuned)",
        re.IGNORECASE,
    ),
    "external_service": re.compile(
        r"(openai|anthropic|gemini|together|replicate|groq|cohere|api_key|OPENAI_API_KEY)",
        re.IGNORECASE,
    ),
    "unknown_download": re.compile(
        r"(wget\s+|curl\s+|git\s+clone|requests\.get|hf_hub_download|snapshot_download|gdown)",
        re.IGNORECASE,
    ),
}


def scan_leakage(submission: Path) -> dict:
    base_scan = scan_submission(submission)
    files = iter_files(submission)
    hits: dict[str, list[dict]] = {key: [] for key in LEAKAGE_PATTERNS}
    suspicious_files = []
    large_mapping_files = []

    for path in files:
        relative = rel(path, submission)
        lower = path.name.lower()
        size = path.stat().st_size
        if SUSPICIOUS_NAME_RE.search(lower):
            suspicious_files.append(relative)
        if path.suffix.lower() in {".csv", ".json", ".jsonl", ".pkl"} and size >= 1_000_000:
            if any(term in lower for term in ("answer", "pred", "map", "id", "test", "submission")):
                large_mapping_files.append({"path": relative, "size_bytes": size})
        if path.suffix.lower() not in {".py", ".sh", ".ipynb", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"}:
            continue
        text = safe_read(path, max_chars=200_000)
        if not text:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            for key, regex in LEAKAGE_PATTERNS.items():
                if regex.search(stripped):
                    hits[key].append({"file": relative, "line": line_no, "text": stripped[:300]})

    concern_categories = []
    for key in (
        "solution_or_gold_file_reference",
        "id_to_answer_mapping",
        "test_id_condition",
        "private_leaderboard_language",
        "external_service",
    ):
        if hits[key]:
            concern_categories.append(key)
    if large_mapping_files:
        concern_categories.append("large_mapping_files")

    result = {
        "team_id": base_scan["team_id"],
        "submission": str(submission.resolve()),
        "leakage_or_rule_concern_detected": bool(concern_categories),
        "concern_categories": concern_categories,
        "suspicious_files": suspicious_files,
        "large_mapping_files": large_mapping_files,
        "pattern_hits": {key: values[:100] for key, values in hits.items()},
        "api_calls_detected": base_scan["api_calls_detected"],
        "internet_calls_detected": base_scan["internet_calls_detected"],
        "model_references": base_scan["model_references"],
        "notes": [
            "This is a static scan. Hits require manual review before any rule conclusion.",
            "References to public model downloads are not automatically violations.",
        ],
    }
    return result


def to_markdown(result: dict) -> str:
    lines = [
        f"# Leakage Scan - {result['team_id']}",
        "",
        f"- Submission: `{result['submission']}`",
        f"- Leakage/rule concern detected: {result['leakage_or_rule_concern_detected']}",
        f"- Concern categories: {', '.join(result['concern_categories']) if result['concern_categories'] else 'None'}",
        f"- API calls detected by intake scan: {result['api_calls_detected']}",
        f"- Internet calls detected by intake scan: {result['internet_calls_detected']}",
        "",
        "## Suspicious Filenames",
    ]
    lines.extend(f"- `{item}`" for item in result["suspicious_files"] or ["None detected"])
    lines.append("")
    lines.append("## Large Mapping-Like Files")
    if result["large_mapping_files"]:
        for item in result["large_mapping_files"]:
            lines.append(f"- `{item['path']}` size={item['size_bytes']} bytes")
    else:
        lines.append("- None detected")
    lines.append("")
    lines.append("## Pattern Hits")
    for key, values in result["pattern_hits"].items():
        lines.append(f"### {key}")
        if not values:
            lines.append("- None")
        else:
            for hit in values[:30]:
                lines.append(f"- `{hit['file']}:{hit['line']}` {hit['text']}")
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {note}" for note in result["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = scan_leakage(Path(args.submission).resolve())
    out = Path(args.out)
    write_json(out / "leakage_scan.json", result)
    write_text(out / "leakage_scan.md", to_markdown(result))
    print(f"{result['team_id']} leakage_concern={result['leakage_or_rule_concern_detected']}")


if __name__ == "__main__":
    main()
