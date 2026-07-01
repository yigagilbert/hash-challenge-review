#!/usr/bin/env python3
"""Dependency reproducibility and allowed-resource audit."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from review_utils import rel, safe_read, scan_submission, write_json, write_text


PIN_RE = re.compile(r"(==|~=|>=|<=|>|<|@)")
PRIVATE_INDEX_RE = re.compile(r"(--index-url|--extra-index-url|--find-links|PIP_INDEX_URL)", re.IGNORECASE)
GIT_INSTALL_RE = re.compile(r"(git\+|github\.com|gitlab\.com|bitbucket\.org)", re.IGNORECASE)
EDITABLE_RE = re.compile(r"(^-e\s+|editable\s*=)", re.IGNORECASE)
TOKEN_RE = re.compile(r"(hf_token|huggingface_token|OPENAI_API_KEY|api_key|token=)", re.IGNORECASE)
PAID_API_RE = re.compile(r"(openai|anthropic|gemini|groq|together|replicate|cohere)", re.IGNORECASE)


def parse_dependency_file(path: Path, base: Path) -> dict:
    text = safe_read(path, max_chars=250_000)
    lines = []
    unpinned = []
    git_installs = []
    private_indexes = []
    editable = []
    token_refs = []
    paid_api_refs = []
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append({"line": idx, "text": line[:300]})
        if path.suffix.lower() == ".txt":
            if (
                not line.startswith("-")
                and not PIN_RE.search(line)
                and not line.lower().startswith(("http:", "https:"))
            ):
                unpinned.append({"line": idx, "text": line})
        if GIT_INSTALL_RE.search(line):
            git_installs.append({"line": idx, "text": line})
        if PRIVATE_INDEX_RE.search(line):
            private_indexes.append({"line": idx, "text": line})
        if EDITABLE_RE.search(line):
            editable.append({"line": idx, "text": line})
        if TOKEN_RE.search(line):
            token_refs.append({"line": idx, "text": line})
        if PAID_API_RE.search(line):
            paid_api_refs.append({"line": idx, "text": line})
    return {
        "path": rel(path, base),
        "line_count": len(lines),
        "unpinned_requirements": unpinned,
        "git_installs": git_installs,
        "private_indexes": private_indexes,
        "editable_installs": editable,
        "credential_or_token_references": token_refs,
        "paid_api_references": paid_api_refs,
    }


def audit_dependencies(submission: Path) -> dict:
    scan = scan_submission(submission)
    dep_files = scan["categories"]["requirements_files"] + scan["categories"]["environment_files"]
    parsed = []
    for rel_path in dep_files:
        path = submission / rel_path
        if path.exists():
            parsed.append(parse_dependency_file(path, submission))

    concern_categories = []
    if not dep_files:
        concern_categories.append("missing_requirements_or_environment")
    if any(item["unpinned_requirements"] for item in parsed):
        concern_categories.append("unpinned_packages")
    if any(item["git_installs"] for item in parsed):
        concern_categories.append("git_or_vcs_installs")
    if any(item["private_indexes"] for item in parsed):
        concern_categories.append("private_package_index")
    if any(item["editable_installs"] for item in parsed):
        concern_categories.append("editable_or_local_installs")
    if any(item["credential_or_token_references"] for item in parsed):
        concern_categories.append("credentials_or_tokens_referenced")
    if scan["api_calls_detected"] or any(item["paid_api_references"] for item in parsed):
        concern_categories.append("paid_or_external_api_reference")
    if scan["gpu_required_likely"]:
        concern_categories.append("gpu_cuda_assumptions")
    if scan["model_references"] and not scan["categories"]["model_files"]:
        concern_categories.append("external_model_download_required")

    return {
        "team_id": scan["team_id"],
        "submission": str(submission.resolve()),
        "dependency_files": dep_files,
        "parsed_dependency_files": parsed,
        "model_files": scan["categories"]["model_files"],
        "model_references": scan["model_references"],
        "gpu_required_likely": scan["gpu_required_likely"],
        "cpu_fallback_detected": scan["cpu_fallback_detected"],
        "dependency_concern_detected": bool(concern_categories),
        "concern_categories": sorted(set(concern_categories)),
        "notes": [
            "Public Hugging Face model references are acceptable only if accessible without private credentials.",
            "Unpinned packages reduce reproducibility but are not alone a rule violation.",
            "External API references require manual rule review because the challenge disallows paid services/free trials requiring a credit card.",
        ],
    }


def to_markdown(result: dict) -> str:
    lines = [
        f"# Dependency Audit - {result['team_id']}",
        "",
        f"- Submission: `{result['submission']}`",
        f"- Dependency concern detected: {result['dependency_concern_detected']}",
        f"- Concern categories: {', '.join(result['concern_categories']) if result['concern_categories'] else 'None'}",
        f"- GPU required likely: {result['gpu_required_likely']}",
        f"- CPU fallback detected: {result['cpu_fallback_detected']}",
        "",
        "## Dependency Files",
    ]
    lines.extend(f"- `{item}`" for item in result["dependency_files"] or ["None detected"])
    lines.append("")
    lines.append("## Model Files")
    lines.extend(f"- `{item}`" for item in result["model_files"] or ["None detected"])
    lines.append("")
    lines.append("## Model References")
    lines.extend(f"- `{item}`" for item in result["model_references"] or ["None detected"])
    lines.append("")
    lines.append("## Parsed Findings")
    for item in result["parsed_dependency_files"]:
        lines.append(f"### `{item['path']}`")
        for key in (
            "unpinned_requirements",
            "git_installs",
            "private_indexes",
            "editable_installs",
            "credential_or_token_references",
            "paid_api_references",
        ):
            values = item[key]
            lines.append(f"- {key}: {len(values)}")
            for hit in values[:20]:
                lines.append(f"  - line {hit['line']}: `{hit['text']}`")
    if not result["parsed_dependency_files"]:
        lines.append("- No dependency files parsed.")
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {note}" for note in result["notes"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = audit_dependencies(Path(args.submission).resolve())
    out = Path(args.out)
    write_json(out / "dependency_audit.json", result)
    write_text(out / "dependency_audit.md", to_markdown(result))
    print(f"{result['team_id']} dependency_concern={result['dependency_concern_detected']}")


if __name__ == "__main__":
    main()
