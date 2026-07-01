#!/usr/bin/env python3
"""Compare prediction files across teams for suspicious similarity."""

from __future__ import annotations

import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path

from review_utils import iter_files, write_json, write_text


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def read_prediction(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            if not header or header[0].lower() not in {"id", "row_id", "uid"}:
                return None
            pred_cols = [col for col in header[1:] if col]
            if not pred_cols:
                return None
            rows = {}
            for row in reader:
                row_id = row.get(header[0], "")
                values = tuple(normalize(row.get(col, "")) for col in pred_cols)
                rows[row_id] = values
            if len(rows) < 100:
                return None
            return {"path": str(path), "header": header, "row_count": len(rows), "rows": rows}
    except Exception:
        return None


def team_from_path(path: Path, root: Path) -> str:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return path.parent.name
    if len(parts) >= 1:
        return parts[0]
    return path.parent.name


def compare(a: dict, b: dict) -> dict:
    ids = sorted(set(a["rows"]) & set(b["rows"]))
    if not ids:
        return {"common_ids": 0, "exact_row_match_rate": None, "any_column_match_rate": None}
    exact = 0
    any_col = 0
    for row_id in ids:
        av = a["rows"][row_id]
        bv = b["rows"][row_id]
        if av == bv:
            exact += 1
        if any(x and x in bv for x in av):
            any_col += 1
    return {
        "common_ids": len(ids),
        "exact_row_match_count": exact,
        "exact_row_match_rate": exact / len(ids),
        "any_column_match_count": any_col,
        "any_column_match_rate": any_col / len(ids),
    }


def run(submissions: Path) -> dict:
    files = []
    for path in iter_files(submissions):
        if path.suffix.lower() != ".csv":
            continue
        lower = str(path).lower()
        if any(skip in lower for skip in ("manual_audit_sample", "decision_table", "format_validation")):
            continue
        pred = read_prediction(path)
        if pred:
            pred["team"] = team_from_path(path, submissions)
            files.append(pred)

    pairs = []
    for a, b in combinations(files, 2):
        if a["team"] == b["team"]:
            continue
        metrics = compare(a, b)
        concern = (
            metrics["common_ids"]
            and (
                (metrics.get("exact_row_match_rate") or 0) >= 0.98
                or (metrics.get("any_column_match_rate") or 0) >= 0.98
            )
        )
        pairs.append(
            {
                "team_a": a["team"],
                "file_a": a["path"],
                "team_b": b["team"],
                "file_b": b["path"],
                "metrics": metrics,
                "potential_similarity_concern": bool(concern),
            }
        )

    return {
        "submissions_root": str(submissions.resolve()),
        "prediction_files_compared": [
            {"team": item["team"], "path": item["path"], "row_count": item["row_count"], "header": item["header"]}
            for item in files
        ],
        "pairwise_comparisons": sorted(
            pairs,
            key=lambda row: row["metrics"].get("exact_row_match_rate") or 0,
            reverse=True,
        ),
        "concerns": [row for row in pairs if row["potential_similarity_concern"]],
        "notes": [
            "High similarity is not an accusation. It requires organiser review in context.",
            "Submitted/generated predictions may legitimately match if teams ensemble public baselines or reference-like outputs.",
        ],
    }


def to_markdown(result: dict) -> str:
    lines = [
        "# Cross-Team Prediction Similarity Report",
        "",
        f"- Submissions root: `{result['submissions_root']}`",
        f"- Prediction files compared: {len(result['prediction_files_compared'])}",
        f"- Potential concerns: {len(result['concerns'])}",
        "",
        "## Prediction Files",
    ]
    for item in result["prediction_files_compared"]:
        lines.append(f"- `{item['team']}` `{item['path']}` rows={item['row_count']}")
    lines.append("")
    lines.append("## Highest Pairwise Similarities")
    for item in result["pairwise_comparisons"][:30]:
        metrics = item["metrics"]
        lines.append(
            f"- `{item['team_a']}` vs `{item['team_b']}` common={metrics['common_ids']} "
            f"exact_rate={metrics.get('exact_row_match_rate')} any_col_rate={metrics.get('any_column_match_rate')} "
            f"concern={item['potential_similarity_concern']}"
        )
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {note}" for note in result["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submissions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = run(Path(args.submissions).resolve())
    out = Path(args.out)
    write_json(out / "cross_team_similarity_report.json", result)
    write_text(out / "cross_team_similarity_report.md", to_markdown(result))
    print(json.dumps({"files": len(result["prediction_files_compared"]), "concerns": len(result["concerns"])}, indent=2))


if __name__ == "__main__":
    main()
