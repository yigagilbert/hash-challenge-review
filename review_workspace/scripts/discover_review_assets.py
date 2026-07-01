#!/usr/bin/env python3
"""Discover official assets, evaluation files, and participant folders."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from review_utils import ensure_dir, human_size, iter_files, rel, team_id_from_path, write_json, write_text


EVAL_FILE_RE = (
    "rouge_1_f1",
    "rouge_l_f1",
    "afrollm_judge",
    "afrolm_bertscore",
    "benchmark.csv",
    "metrics_check",
)
OFFICIAL_DATA_NAMES = {
    "train.csv",
    "val.csv",
    "validation.csv",
    "test.csv",
    "samplesubmission.csv",
    "sample_submission.csv",
    "sample submission.csv",
}


def dir_size(path: Path) -> int:
    return sum((p.stat().st_size for p in iter_files(path) if p.exists()), 0)


def top_tree(root: Path, max_depth: int = 3) -> list[str]:
    rows: list[str] = []
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        try:
            depth = len(path.relative_to(root).parts)
        except ValueError:
            continue
        if depth > max_depth:
            continue
        prefix = "  " * (depth - 1)
        marker = "/" if path.is_dir() else ""
        rows.append(f"{prefix}{path.name}{marker}")
    return rows


def detect_assets(root: Path) -> dict:
    root = root.resolve()
    files = iter_files(root)
    top_dirs = [p for p in root.iterdir() if p.is_dir()]

    eval_dirs: defaultdict[str, int] = defaultdict(int)
    official_data = []
    sample_files = []
    archive_files = []
    leaderboard_files = []

    for path in files:
        lower = path.name.lower()
        rel_path = rel(path, root)
        if any(key in lower for key in EVAL_FILE_RE):
            score = 5 if "code review" not in str(path.parent).lower() else 1
            eval_dirs[str(path.parent)] += score
        if lower in OFFICIAL_DATA_NAMES:
            official_data.append(rel_path)
        if "sample" in lower and path.suffix.lower() == ".csv":
            sample_files.append(rel_path)
        if path.suffix.lower() in {".zip", ".rar", ".7z", ".gz", ".tgz"} or lower.endswith(".tar.gz"):
            archive_files.append(rel_path)
        if "leaderboard" in lower:
            leaderboard_files.append(rel_path)

    submissions_dir = None
    participant_folders = []
    for folder in top_dirs:
        children = [p for p in folder.iterdir() if p.is_dir()]
        ranked = [p for p in children if p.name.strip().startswith("#")]
        if len(ranked) >= 2:
            submissions_dir = folder
            participant_folders = sorted(ranked, key=lambda p: p.name)
            break

    detected_eval = None
    if eval_dirs:
        detected_eval = max(eval_dirs.items(), key=lambda item: item[1])[0]

    participant_records = []
    for folder in participant_folders:
        size = dir_size(folder)
        file_count = len(iter_files(folder))
        participant_records.append(
            {
                "team_id": team_id_from_path(folder),
                "folder": str(folder),
                "relative_folder": rel(folder, root),
                "file_count": file_count,
                "total_size_bytes": size,
                "total_size": human_size(size),
                "empty": file_count == 0,
            }
        )

    name_groups: defaultdict[str, list[str]] = defaultdict(list)
    for record in participant_records:
        name_groups[record["relative_folder"].split("/", 1)[-1].lower()].append(record["relative_folder"])
    duplicate_like = [paths for paths in name_groups.values() if len(paths) > 1]

    misplaced = []
    if submissions_dir:
        for path in submissions_dir.iterdir():
            if path.is_file():
                misplaced.append(rel(path, root))

    inventory = {
        "root": str(root),
        "top_level_tree_max_depth_3": top_tree(root, 3),
        "top_level_directories": [rel(p, root) for p in top_dirs],
        "detected_evaluation_folder": detected_eval,
        "detected_submissions_folder": str(submissions_dir) if submissions_dir else None,
        "detected_official_data_files": sorted(official_data),
        "detected_sample_submission_files": sorted(sample_files),
        "detected_official_evaluation_files": sorted(
            rel(p, root)
            for p in files
            if detected_eval and str(p.parent) == detected_eval
        ),
        "candidate_leaderboard_score_files": sorted(leaderboard_files),
        "participant_folder_count": len(participant_records),
        "participant_folders": participant_records,
        "empty_or_suspicious_folders": [
            record for record in participant_records if record["empty"] or record["file_count"] <= 2
        ],
        "duplicate_looking_folders": duplicate_like,
        "archive_files": sorted(archive_files),
        "misplaced_files": sorted(misplaced),
        "top_level_sizes": [
            {
                "path": rel(p, root),
                "size_bytes": dir_size(p) if p.is_dir() else p.stat().st_size,
                "size": human_size(dir_size(p) if p.is_dir() else p.stat().st_size),
            }
            for p in sorted(root.iterdir())
        ],
    }

    asset_discovery = {
        "root": str(root),
        "candidate_evaluation_files": inventory["detected_official_evaluation_files"],
        "candidate_evaluation_folder": detected_eval,
        "candidate_official_data_files": inventory["detected_official_data_files"],
        "candidate_sample_submission_files": inventory["detected_sample_submission_files"],
        "candidate_gold_reference_files": [
            p
            for p in inventory["detected_official_evaluation_files"] + inventory["detected_official_data_files"]
            if any(term in p.lower() for term in ("ref", "gold", "truth", "answer", "val"))
        ],
        "candidate_participant_submission_folders": participant_records,
        "candidate_leaderboard_score_file": leaderboard_files[0] if leaderboard_files else None,
        "compressed_archives": inventory["archive_files"],
        "missing_expected_folders": [
            name
            for name, found in {
                "official_data_folder": bool(inventory["detected_official_data_files"]),
                "evaluation_folder": bool(detected_eval),
                "submissions_folder": bool(submissions_dir),
            }.items()
            if not found
        ],
    }
    return {"inventory": inventory, "asset_discovery": asset_discovery}


def inventory_md(data: dict) -> str:
    rows = data["participant_folders"]
    lines = [
        "# Folder Inventory",
        "",
        f"- Root: `{data['root']}`",
        f"- Detected evaluation folder: `{data['detected_evaluation_folder']}`",
        f"- Detected submissions folder: `{data['detected_submissions_folder']}`",
        f"- Participant/team folder count: {data['participant_folder_count']}",
        "",
        "## Top-Level Tree",
        "```text",
        "\n".join(data["top_level_tree_max_depth_3"][:400]),
        "```",
        "",
        "## Participant Folders",
        "| Team id | Folder | Files | Size | Empty |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['team_id']}` | `{row['relative_folder']}` | {row['file_count']} | "
            f"{row['total_size']} | {row['empty']} |"
        )
    lines.extend(
        [
            "",
            "## Official/Evaluation Files",
            "",
            "### Evaluation",
        ]
    )
    lines.extend(f"- `{item}`" for item in data["detected_official_evaluation_files"] or ["None detected"])
    lines.append("")
    lines.append("### Official Data")
    lines.extend(f"- `{item}`" for item in data["detected_official_data_files"] or ["None detected locally"])
    lines.append("")
    lines.append("### Archives")
    lines.extend(f"- `{item}`" for item in data["archive_files"] or ["None detected"])
    lines.append("")
    lines.append("### Empty or Suspicious Folders")
    if data["empty_or_suspicious_folders"]:
        for row in data["empty_or_suspicious_folders"]:
            lines.append(f"- `{row['relative_folder']}` files={row['file_count']} size={row['total_size']}")
    else:
        lines.append("- None detected")
    lines.append("")
    lines.append("### Misplaced Files")
    lines.extend(f"- `{item}`" for item in data["misplaced_files"] or ["None detected"])
    return "\n".join(lines)


def asset_md(data: dict) -> str:
    lines = [
        "# Review Asset Discovery",
        "",
        f"- Root: `{data['root']}`",
        f"- Candidate evaluation folder: `{data['candidate_evaluation_folder']}`",
        f"- Candidate leaderboard score file: `{data['candidate_leaderboard_score_file']}`",
        "",
        "## Candidate Evaluation Files",
    ]
    lines.extend(f"- `{item}`" for item in data["candidate_evaluation_files"] or ["None detected"])
    lines.append("")
    lines.append("## Candidate Official Data Files")
    lines.extend(f"- `{item}`" for item in data["candidate_official_data_files"] or ["None detected locally"])
    lines.append("")
    lines.append("## Candidate Sample Submission Files")
    lines.extend(f"- `{item}`" for item in data["candidate_sample_submission_files"] or ["None detected locally"])
    lines.append("")
    lines.append("## Candidate Participant Folders")
    for item in data["candidate_participant_submission_folders"]:
        lines.append(f"- `{item['team_id']}` -> `{item['relative_folder']}` ({item['file_count']} files, {item['total_size']})")
    lines.append("")
    lines.append("## Missing Expected Local Assets")
    lines.extend(f"- `{item}`" for item in data["missing_expected_folders"] or ["None"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="Main review folder")
    parser.add_argument("--out", default="review_outputs", help="Output directory")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out)
    ensure_dir(out)
    result = detect_assets(root)

    write_json(out / "folder_inventory.json", result["inventory"])
    write_text(out / "folder_inventory.md", inventory_md(result["inventory"]))
    write_json(out / "review_asset_discovery.json", result["asset_discovery"])
    write_text(out / "review_asset_discovery.md", asset_md(result["asset_discovery"]))

    print(json.dumps(result["asset_discovery"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
