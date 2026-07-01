#!/usr/bin/env python3
"""Validate Zindi prediction/submission CSV format."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from review_utils import write_json, write_text


ACCEPTABLE_SCHEMAS = [
    ["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"],
    ["ID", "Answer"],
    ["ID", "answer"],
    ["ID", "Target"],
]


def read_csv_rows(path: Path) -> tuple[list[str], list[dict], str | None]:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            rows = list(reader)
        return header, rows, None
    except Exception as exc:  # noqa: BLE001
        return [], [], f"{type(exc).__name__}: {exc}"


def profile_prediction(path: Path, expected: Path | None = None, data: Path | None = None) -> dict:
    header, rows, error = read_csv_rows(path)
    id_col = header[0] if header else None
    pred_cols = [col for col in header if col != id_col]
    ids = [row.get(id_col, "") for row in rows] if id_col else []
    id_counts = Counter(ids)
    duplicate_ids = sorted([row_id for row_id, count in id_counts.items() if count > 1])

    required_schema_ok = any(header == schema for schema in ACCEPTABLE_SCHEMAS)
    id_present = bool(id_col and id_col.lower() in {"id", "row_id", "uid"})
    prediction_cols_present = bool(pred_cols)

    empty_rows = []
    length_by_col: dict[str, dict] = {}
    for idx, row in enumerate(rows, start=2):
        values = [str(row.get(col, "") or "").strip() for col in pred_cols]
        if pred_cols and all(not value for value in values):
            empty_rows.append(idx)
    for col in pred_cols:
        lengths = [len(str(row.get(col, "") or "").strip()) for row in rows]
        nonempty = [v for v in lengths if v > 0]
        length_by_col[col] = {
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "mean": mean(lengths) if lengths else None,
            "empty_count": len(lengths) - len(nonempty),
        }

    expected_summary = None
    if expected:
        exp_header, exp_rows, exp_error = read_csv_rows(expected)
        exp_id_col = exp_header[0] if exp_header else None
        exp_ids = [row.get(exp_id_col, "") for row in exp_rows] if exp_id_col else []
        expected_summary = {
            "path": str(expected.resolve()),
            "read_error": exp_error,
            "header": exp_header,
            "row_count": len(exp_rows),
            "row_count_matches": len(exp_rows) == len(rows),
            "ids_match_exact_order": exp_ids == ids,
            "missing_expected_ids": sorted(set(exp_ids) - set(ids))[:50],
            "unexpected_prediction_ids": sorted(set(ids) - set(exp_ids))[:50],
        }

    language_distribution = None
    if data:
        data_header, data_rows, data_error = read_csv_rows(data)
        lang_cols = [col for col in data_header if col.lower() in {"language", "lang", "locale", "country_language"}]
        if data_error:
            language_distribution = {"read_error": data_error}
        elif lang_cols:
            col = lang_cols[0]
            language_distribution = {"column": col, "counts": dict(Counter(row.get(col, "") for row in data_rows))}
        else:
            language_distribution = {"column": None, "counts": {}, "note": "No language column detected."}

    problems = []
    if error:
        problems.append("csv_read_error")
    if not id_present:
        problems.append("missing_id_column")
    if not prediction_cols_present:
        problems.append("missing_prediction_columns")
    if not required_schema_ok:
        problems.append("nonstandard_schema")
    if duplicate_ids:
        problems.append("duplicate_ids")
    if empty_rows:
        problems.append("empty_prediction_rows")
    if expected_summary and not expected_summary["row_count_matches"]:
        problems.append("row_count_mismatch_expected")
    if expected_summary and not expected_summary["ids_match_exact_order"]:
        problems.append("id_order_or_set_mismatch_expected")

    return {
        "prediction_file": str(path.resolve()),
        "read_error": error,
        "header": header,
        "row_count": len(rows),
        "id_column": id_col,
        "prediction_columns": pred_cols,
        "acceptable_schema_exact_match": required_schema_ok,
        "duplicate_id_count": len(duplicate_ids),
        "duplicate_ids_sample": duplicate_ids[:50],
        "empty_prediction_row_count": len(empty_rows),
        "empty_prediction_rows_sample": empty_rows[:50],
        "prediction_length_stats": length_by_col,
        "expected_comparison": expected_summary,
        "language_distribution": language_distribution,
        "valid_format": not problems or problems == ["nonstandard_schema"],
        "problems": problems,
        "notes": [
            "Observed challenge submissions use ID,TargetRLF1,TargetR1F1,TargetLLM.",
            "Row-count and ID validation require official Test.csv or SampleSubmission.csv.",
        ],
    }


def to_markdown(result: dict) -> str:
    lines = [
        "# Submission Format Validation",
        "",
        f"- Prediction file: `{result['prediction_file']}`",
        f"- Header: `{', '.join(result['header'])}`",
        f"- Row count: {result['row_count']}",
        f"- Valid format: {result['valid_format']}",
        f"- Problems: {', '.join(result['problems']) if result['problems'] else 'None'}",
        f"- Duplicate IDs: {result['duplicate_id_count']}",
        f"- Empty prediction rows: {result['empty_prediction_row_count']}",
        "",
        "## Prediction Length Stats",
    ]
    for col, stats in result["prediction_length_stats"].items():
        lines.append(
            f"- `{col}` min={stats['min']} mean={stats['mean']} max={stats['max']} "
            f"empty={stats['empty_count']}"
        )
    if result["expected_comparison"]:
        exp = result["expected_comparison"]
        lines.extend(
            [
                "",
                "## Expected File Comparison",
                f"- Expected file: `{exp['path']}`",
                f"- Expected row count: {exp['row_count']}",
                f"- Row count matches: {exp['row_count_matches']}",
                f"- IDs match exact order: {exp['ids_match_exact_order']}",
                f"- Missing expected IDs sample: {exp['missing_expected_ids']}",
                f"- Unexpected prediction IDs sample: {exp['unexpected_prediction_ids']}",
            ]
        )
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {note}" for note in result["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--expected")
    parser.add_argument("--data")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = profile_prediction(
        Path(args.pred).resolve(),
        Path(args.expected).resolve() if args.expected else None,
        Path(args.data).resolve() if args.data else None,
    )
    out = Path(args.out)
    write_json(out / "format_validation.json", result)
    write_text(out / "format_validation.md", to_markdown(result))
    print(f"valid_format={result['valid_format']} rows={result['row_count']} problems={','.join(result['problems'])}")


if __name__ == "__main__":
    main()
