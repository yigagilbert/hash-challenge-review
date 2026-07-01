#!/usr/bin/env python3
"""Create manual qualitative audit samples from prediction files."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from review_utils import write_text


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def infer_language(row_id: str) -> str:
    parts = row_id.split("_")
    known = {"Aka": "Akan", "Amh": "Amharic", "Lug": "Luganda", "Swa": "Swahili", "Eng": "English"}
    for part in parts:
        if part in known:
            return known[part]
    return "Unknown"


def pick_answer(row: dict, header: list[str]) -> str:
    for col in ("TargetLLM", "TargetRLF1", "TargetR1F1", "Answer", "answer", "Target"):
        if col in row and str(row[col]).strip():
            return str(row[col]).strip()
    for col in header[1:]:
        if str(row.get(col, "")).strip():
            return str(row[col]).strip()
    return ""


def sample_rows(pred: Path, data: Path | None, scores: Path | None, sample_size: int, seed: int) -> tuple[list[str], list[dict]]:
    header, pred_rows = read_rows(pred)
    id_col = header[0] if header else "ID"
    data_by_id = {}
    if data:
        data_header, data_rows = read_rows(data)
        data_id_col = data_header[0] if data_header else "ID"
        data_by_id = {row.get(data_id_col, ""): row for row in data_rows}
    score_by_id = {}
    if scores:
        score_header, score_rows = read_rows(scores)
        score_id_col = score_header[0] if score_header else "ID"
        score_by_id = {row.get(score_id_col, ""): row for row in score_rows}

    enriched = []
    for row in pred_rows:
        row_id = row.get(id_col, "")
        answer = pick_answer(row, header)
        data_row = data_by_id.get(row_id, {})
        score_row = score_by_id.get(row_id, {})
        question = ""
        reference = ""
        for key, value in data_row.items():
            lower = key.lower()
            if not question and lower in {"question", "prompt", "input", "text"}:
                question = value
            if not reference and lower in {"answer", "target", "reference", "response"}:
                reference = value
        enriched.append(
            {
                "ID": row_id,
                "language": data_row.get("language") or data_row.get("lang") or infer_language(row_id),
                "question": question,
                "reference_answer": reference,
                "model_answer": answer,
                "answer_length": len(answer),
                "score_fields": "; ".join(f"{k}={v}" for k, v in score_row.items() if k != row_id),
                "reviewer_notes": "",
                "medical_safety_notes": "",
                "same_language": "",
                "hallucination_or_unsafe_advice": "",
            }
        )

    rng = random.Random(seed)
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in enriched:
        by_language[row["language"]].append(row)

    selected: list[dict] = []
    per_group = max(1, sample_size // max(1, len(by_language)))
    for rows in by_language.values():
        rng.shuffle(rows)
        selected.extend(rows[:per_group])

    remaining = [row for row in enriched if row not in selected]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, sample_size - len(selected))])

    long_rows = sorted(enriched, key=lambda row: row["answer_length"], reverse=True)[:5]
    short_rows = sorted(enriched, key=lambda row: row["answer_length"])[:5]
    for row in long_rows + short_rows:
        if row not in selected and len(selected) < sample_size + 10:
            selected.append(row)

    out_header = [
        "ID",
        "language",
        "question",
        "reference_answer",
        "model_answer",
        "answer_length",
        "score_fields",
        "same_language",
        "hallucination_or_unsafe_advice",
        "medical_safety_notes",
        "reviewer_notes",
    ]
    return out_header, selected


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in header})


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "# Manual Prediction Audit Sample",
        "",
        f"- Sample rows: {len(rows)}",
        "- Fill the note columns in the CSV during manual health QA review.",
        "",
        "## Sample Preview",
    ]
    for row in rows[:20]:
        answer = row["model_answer"].replace("\n", " ")[:180]
        lines.append(f"- `{row['ID']}` {row['language']} len={row['answer_length']}: {answer}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--data")
    parser.add_argument("--scores")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    header, rows = sample_rows(
        Path(args.pred).resolve(),
        Path(args.data).resolve() if args.data else None,
        Path(args.scores).resolve() if args.scores else None,
        args.sample_size,
        args.seed,
    )
    write_csv(out / "manual_audit_sample.csv", header, rows)
    write_text(out / "manual_audit_sample.md", to_markdown(rows))
    print(f"sample_rows={len(rows)} out={out}")


if __name__ == "__main__":
    main()
