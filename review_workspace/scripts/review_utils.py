#!/usr/bin/env python3
"""Shared helpers for the Zindi health QA code-review audit."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shlex
import stat
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any


TEXT_EXTENSIONS = {
    ".py",
    ".sh",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".csv",
    ".ipynb",
    ".cfg",
    ".ini",
}

CODE_EXTENSIONS = {".py", ".sh", ".ipynb", ".r", ".R"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".rar", ".7z"}
MODEL_EXTENSIONS = {
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".onnx",
    ".model",
    ".h5",
}
DATA_EXTENSIONS = {".csv", ".json", ".jsonl", ".parquet", ".feather", ".pkl"}

SUSPICIOUS_NAME_RE = re.compile(
    r"(solution|private|gold|label|labels|answer_key|answers|ground_truth|truth|leak)",
    re.IGNORECASE,
)

API_RE = re.compile(
    r"\b(openai|anthropic|gemini|generativeai|together|replicate|groq|cohere|"
    r"bedrock|vertexai|azure_openai|AsyncOpenAI|ChatCompletion)\b",
    re.IGNORECASE,
)
NETWORK_RE = re.compile(
    r"(requests\.|httpx\.|aiohttp|urllib\.request|wget\s|curl\s|git\s+clone|"
    r"https?://|snapshot_download|hf_hub_download)",
    re.IGNORECASE,
)
HARDCODED_PATH_RE = re.compile(
    r"(/kaggle/|/content/|/mnt/|/home/|/workspace/|/data/|C:\\\\|D:\\\\)",
    re.IGNORECASE,
)
GPU_RE = re.compile(
    r"(cuda|nvidia|vllm|deepspeed|bitsandbytes|bnb|unsloth|qlora|flash_attn|"
    r"tensor_parallel|8gpu|4gpu|torch\.cuda)",
    re.IGNORECASE,
)
CPU_RE = re.compile(r"(cpu fallback|device\s*=\s*[\"']cpu|--device cpu|local_files_only)", re.IGNORECASE)
MODEL_NAME_RE = re.compile(
    r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:-[A-Za-z0-9_.-]+)*)\b"
)

ENTRYPOINT_TERMS = (
    "reproduce",
    "run_all",
    "launch",
    "predict",
    "infer",
    "generate",
    "stage3",
    "stage4",
    "vote",
    "pipeline",
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def human_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def sha256_file(path: Path, limit_bytes: int | None = None) -> str:
    digest = hashlib.sha256()
    read_total = 0
    with path.open("rb") as handle:
        while True:
            if limit_bytes is not None and read_total >= limit_bytes:
                break
            chunk_size = 1024 * 1024
            if limit_bytes is not None:
                chunk_size = min(chunk_size, limit_bytes - read_total)
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            read_total += len(chunk)
    return digest.hexdigest()


def iter_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    result: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__"}]
        for filename in filenames:
            result.append(Path(dirpath) / filename)
    return sorted(result)


def safe_read(path: Path, max_chars: int = 120_000) -> str:
    try:
        if path.stat().st_size > 5_000_000 and path.suffix.lower() != ".csv":
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")[:max_chars]
    except OSError:
        return ""


def csv_profile(path: Path, max_rows_for_empty_check: int | None = None) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "path": str(path),
        "header": [],
        "row_count": None,
        "duplicate_id_count": None,
        "empty_prediction_rows": None,
        "read_error": None,
    }
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            profile["header"] = reader.fieldnames or []
            id_col = profile["header"][0] if profile["header"] else None
            seen: set[str] = set()
            dupes = 0
            empty = 0
            rows = 0
            for row in reader:
                rows += 1
                if id_col:
                    row_id = row.get(id_col, "")
                    if row_id in seen:
                        dupes += 1
                    seen.add(row_id)
                values = [str(v or "").strip() for k, v in row.items() if k != id_col]
                if values and all(not v for v in values):
                    empty += 1
                if max_rows_for_empty_check is not None and rows >= max_rows_for_empty_check:
                    break
            profile["row_count"] = rows
            profile["duplicate_id_count"] = dupes
            profile["empty_prediction_rows"] = empty
    except Exception as exc:  # noqa: BLE001
        profile["read_error"] = f"{type(exc).__name__}: {exc}"
    return profile


def team_id_from_path(path: Path) -> str:
    name = path.name
    match = re.search(r"#\s*(\d+)\s*([A-Za-z0-9_-]+)?", name)
    if match:
        rank = int(match.group(1))
        suffix = match.group(2) or "team"
        suffix = re.sub(r"[^A-Za-z0-9]+", "_", suffix).strip("_").lower()
        return f"team_{rank:03d}_{suffix}"
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return cleaned or "team_unknown"


def rank_from_path(path: Path) -> int | None:
    match = re.search(r"#\s*(\d+)", path.name)
    return int(match.group(1)) if match else None


def participant_name_from_path(path: Path) -> str:
    name = re.sub(r"^#\s*\d+\s*", "", path.name).strip()
    return name or path.name


def file_record(path: Path, base: Path) -> dict[str, Any]:
    try:
        st = path.stat()
        mode = st.st_mode
        executable = bool(mode & stat.S_IXUSR)
        size = int(st.st_size)
    except OSError:
        executable = False
        size = 0
    return {
        "path": rel(path, base),
        "name": path.name,
        "suffix": path.suffix.lower(),
        "size_bytes": size,
        "size": human_size(size),
        "executable": executable,
    }


def scan_text_indicators(path: Path, base: Path, text: str) -> dict[str, Any]:
    lines = text.splitlines()
    matches: dict[str, list[dict[str, Any]]] = {
        "api_calls": [],
        "network_calls": [],
        "hardcoded_paths": [],
        "gpu_terms": [],
        "suspicious_names": [],
    }
    regexes = {
        "api_calls": API_RE,
        "network_calls": NETWORK_RE,
        "hardcoded_paths": HARDCODED_PATH_RE,
        "gpu_terms": GPU_RE,
        "suspicious_names": SUSPICIOUS_NAME_RE,
    }
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        for key, regex in regexes.items():
            if regex.search(stripped):
                matches[key].append(
                    {
                        "file": rel(path, base),
                        "line": idx,
                        "text": stripped[:260],
                    }
                )
    return matches


def detect_model_names(text: str) -> list[str]:
    names = sorted(set(MODEL_NAME_RE.findall(text)))
    ignore_prefixes = ("http", "https", "www", "api", "zindi")
    result = []
    for name in names:
        if name.lower().startswith(ignore_prefixes):
            continue
        if len(name) > 120:
            continue
        result.append(name)
    return result[:80]


def classify_submission(scan: dict[str, Any]) -> str:
    cats = scan["categories"]
    has_code = bool(cats["python_scripts"] or cats["shell_scripts"] or cats["notebooks"])
    has_notebooks = bool(cats["notebooks"])
    only_notebooks = has_notebooks and not cats["python_scripts"] and not cats["shell_scripts"]
    has_prediction = bool(cats["prediction_files"])
    has_model = bool(cats["model_files"] or cats["tokenizer_files"])
    has_model_reference = bool(scan["model_references"])
    has_requirements = bool(cats["requirements_files"] or cats["environment_files"])
    has_readme = bool(cats["readme_files"] or cats["documentation_files"])
    clear_entry = bool(scan["entrypoint_candidates"])
    meaningful = has_code or has_prediction or has_model or has_readme or has_requirements

    if scan.get("conflict_of_interest"):
        return "CONFLICT_OF_INTEREST"
    if not meaningful:
        return "EMPTY_OR_INVALID"
    if has_prediction and not has_code and not has_model:
        return "PREDICTION_ONLY"
    if has_model and not has_code:
        return "MODEL_ONLY"
    if only_notebooks:
        return "NOTEBOOK_ONLY"
    if has_code and (has_model or has_model_reference) and has_requirements and clear_entry:
        return "FULL_REPRODUCIBLE_SOLUTION"
    if has_code:
        return "CODE_ONLY"
    return "INCOMPLETE_OR_UNCLEAR"


def scan_submission(submission: Path) -> dict[str, Any]:
    submission = submission.resolve()
    files = iter_files(submission)
    total_size = sum((p.stat().st_size for p in files if p.exists()), 0)
    records = [file_record(p, submission) for p in files]
    suffix_counts = Counter(r["suffix"] or "[none]" for r in records)

    categories: dict[str, list[str]] = {
        "readme_files": [],
        "documentation_files": [],
        "requirements_files": [],
        "environment_files": [],
        "notebooks": [],
        "python_scripts": [],
        "shell_scripts": [],
        "training_code": [],
        "inference_code": [],
        "evaluation_code": [],
        "model_files": [],
        "tokenizer_files": [],
        "config_files": [],
        "prediction_files": [],
        "logs": [],
        "data_files": [],
        "archives": [],
        "hidden_files": [],
        "large_files": [],
        "suspicious_files": [],
        "cache_files": [],
    }

    text_blob_parts: list[str] = []
    findings: dict[str, list[dict[str, Any]]] = {
        "api_calls": [],
        "network_calls": [],
        "hardcoded_paths": [],
        "gpu_terms": [],
        "suspicious_names": [],
    }

    for path in files:
        rec_path = rel(path, submission)
        lower_name = path.name.lower()
        lower_rel = rec_path.lower()
        suffix = path.suffix.lower()
        size = path.stat().st_size

        if lower_name.startswith("."):
            categories["hidden_files"].append(rec_path)
        if "__pycache__" in lower_rel or suffix == ".pyc":
            categories["cache_files"].append(rec_path)
        if size >= 50 * 1024 * 1024:
            categories["large_files"].append(rec_path)
        if suffix in ARCHIVE_EXTENSIONS or lower_name.endswith(".tar.gz"):
            categories["archives"].append(rec_path)
        if SUSPICIOUS_NAME_RE.search(lower_name):
            categories["suspicious_files"].append(rec_path)
        if "readme" in lower_name:
            categories["readme_files"].append(rec_path)
        if suffix == ".pdf" or "doc" in lower_name or "report" in lower_name or "documentation" in lower_name:
            categories["documentation_files"].append(rec_path)
        if "requirements" in lower_name and suffix in {".txt", ".pip"}:
            categories["requirements_files"].append(rec_path)
        if suffix in {".yml", ".yaml"} and ("env" in lower_name or "conda" in lower_name or "environment" in lower_name):
            categories["environment_files"].append(rec_path)
        if lower_name == "pyproject.toml" or lower_name.startswith("pyproject"):
            categories["environment_files"].append(rec_path)
        if suffix == ".ipynb":
            categories["notebooks"].append(rec_path)
        if suffix == ".py":
            categories["python_scripts"].append(rec_path)
        if suffix == ".sh":
            categories["shell_scripts"].append(rec_path)
        if suffix in {".yaml", ".yml", ".toml", ".json", ".cfg", ".ini"}:
            categories["config_files"].append(rec_path)
        if suffix in MODEL_EXTENSIONS:
            categories["model_files"].append(rec_path)
        if "tokenizer" in lower_name or lower_name in {"vocab.json", "merges.txt", "sentencepiece.bpe.model"}:
            categories["tokenizer_files"].append(rec_path)
        if suffix == ".csv":
            if any(term in lower_name for term in ("submission", "sub_", "sub-", "go", "swap", "judgecol", "hedge", "vote")):
                categories["prediction_files"].append(rec_path)
            elif lower_name not in {"train.csv", "val.csv", "test.csv", "sample_submission.csv", "samplesubmission.csv"}:
                categories["prediction_files"].append(rec_path)
            categories["data_files"].append(rec_path)
        if suffix in DATA_EXTENSIONS and suffix != ".csv":
            categories["data_files"].append(rec_path)
        if suffix in {".log", ".out"} or "log" in lower_name:
            categories["logs"].append(rec_path)

        if any(term in lower_name for term in ("train", "finetune", "fine_tune", "sft", "qlora")) and suffix in CODE_EXTENSIONS:
            categories["training_code"].append(rec_path)
        if any(term in lower_name for term in ("infer", "predict", "generate", "vllm", "reproduce", "pipeline", "vote")) and suffix in CODE_EXTENSIONS:
            categories["inference_code"].append(rec_path)
        if any(term in lower_name for term in ("eval", "score", "metric")) and suffix in CODE_EXTENSIONS:
            categories["evaluation_code"].append(rec_path)

        if suffix in TEXT_EXTENSIONS and size <= 5_000_000:
            text = safe_read(path)
            if text:
                text_blob_parts.append(f"\n# FILE: {rec_path}\n{text[:80_000]}")
                per_file = scan_text_indicators(path, submission, text)
                for key, values in per_file.items():
                    findings[key].extend(values[:25])

    entrypoints = []
    for item in (
        categories["shell_scripts"]
        + categories["python_scripts"]
        + categories["notebooks"]
    ):
        lower = Path(item).name.lower()
        if any(term in lower for term in ENTRYPOINT_TERMS):
            entrypoints.append(item)

    text_blob = "\n".join(text_blob_parts)
    model_refs = detect_model_names(text_blob)
    gpu_required = bool(findings["gpu_terms"] or re.search(GPU_RE, text_blob))
    cpu_fallback = bool(CPU_RE.search(text_blob))
    internet_calls = findings["network_calls"]
    api_calls = findings["api_calls"]

    scan: dict[str, Any] = {
        "original_path": str(submission),
        "folder_name": submission.name,
        "team_id": team_id_from_path(submission),
        "participant_name": participant_name_from_path(submission),
        "leaderboard_rank": rank_from_path(submission),
        "file_count": len(files),
        "total_size_bytes": total_size,
        "total_size": human_size(total_size),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "files": records,
        "largest_files": sorted(records, key=lambda r: r["size_bytes"], reverse=True)[:20],
        "categories": {k: sorted(set(v)) for k, v in categories.items()},
        "entrypoint_candidates": sorted(set(entrypoints)),
        "model_references": model_refs,
        "gpu_required_likely": gpu_required,
        "cpu_fallback_detected": cpu_fallback,
        "internet_calls_detected": bool(internet_calls),
        "api_calls_detected": bool(api_calls),
        "findings": {k: v[:100] for k, v in findings.items()},
        "conflict_of_interest": False,
    }
    scan["submission_type"] = classify_submission(scan)
    return scan


def markdown_list(items: list[str], empty: str = "None detected") -> str:
    if not items:
        return f"- {empty}"
    return "\n".join(f"- `{item}`" for item in items)


def bool_text(value: bool) -> str:
    return "Yes" if value else "No"


def make_intake_markdown(scan: dict[str, Any]) -> str:
    cats = scan["categories"]
    lines = [
        f"# Submission Discovery - {scan['participant_name']}",
        "",
        f"- Original folder path: `{scan['original_path']}`",
        f"- Team id: `{scan['team_id']}`",
        f"- Leaderboard rank inferred from folder: `{scan.get('leaderboard_rank')}`",
        f"- Detected submission type: `{scan['submission_type']}`",
        f"- File count: {scan['file_count']}",
        f"- Total size: {scan['total_size']}",
        f"- GPU required likely: {bool_text(scan['gpu_required_likely'])}",
        f"- CPU fallback detected: {bool_text(scan['cpu_fallback_detected'])}",
        f"- Internet calls detected: {bool_text(scan['internet_calls_detected'])}",
        f"- API calls detected: {bool_text(scan['api_calls_detected'])}",
        "",
        "## Key Files",
        "",
        "### README files",
        markdown_list(cats["readme_files"]),
        "",
        "### Documentation/report files",
        markdown_list(cats["documentation_files"]),
        "",
        "### Requirements/environment files",
        markdown_list(cats["requirements_files"] + cats["environment_files"]),
        "",
        "### Notebook files",
        markdown_list(cats["notebooks"]),
        "",
        "### Python/shell code",
        markdown_list(cats["python_scripts"][:80] + cats["shell_scripts"][:40]),
        "",
        "### Inference entry point candidates",
        markdown_list(scan["entrypoint_candidates"]),
        "",
        "### Model/checkpoint/tokenizer files",
        markdown_list(cats["model_files"] + cats["tokenizer_files"]),
        "",
        "### Model references detected in text/config",
        markdown_list(scan["model_references"]),
        "",
        "### Prediction/submission CSV files",
        markdown_list(cats["prediction_files"]),
        "",
        "### Archives",
        markdown_list(cats["archives"]),
        "",
        "### Suspicious or review-sensitive files",
        markdown_list(cats["suspicious_files"]),
        "",
        "## Largest Files",
    ]
    if scan["largest_files"]:
        for record in scan["largest_files"][:15]:
            lines.append(f"- `{record['path']}` - {record['size']}")
    else:
        lines.append("- None")

    lines.extend(["", "## Static Flags"])
    for key in ("api_calls", "network_calls", "hardcoded_paths", "gpu_terms", "suspicious_names"):
        values = scan["findings"].get(key, [])
        lines.append(f"### {key.replace('_', ' ').title()}")
        if not values:
            lines.append("- None detected")
        else:
            for item in values[:25]:
                lines.append(f"- `{item['file']}:{item['line']}` {item['text']}")
    return "\n".join(lines)


def shell_quote(path: str | Path) -> str:
    return shlex.quote(str(path))


def infer_setup_commands(scan: dict[str, Any]) -> list[str]:
    cmds: list[str] = [
        "python -m venv .venv",
        "source .venv/bin/activate",
        "python -m pip install --upgrade pip",
    ]
    reqs = scan["categories"]["requirements_files"]
    envs = scan["categories"]["environment_files"]
    for req in reqs[:3]:
        cmds.append(f"python -m pip install -r {shell_quote(req)}")
    if any(Path(e).name.lower().startswith("pyproject") or Path(e).suffix.lower() == ".toml" for e in envs):
        cmds.append("python -m pip install -e .")
    if not reqs and not envs:
        cmds.append("# No requirements/environment file detected. Install dependencies from README manually.")
    return cmds


def infer_run_command(scan: dict[str, Any]) -> str:
    commands = infer_run_commands(scan)
    return " && ".join(commands) if commands else "echo 'No clear inference entry point detected.'; exit 2"


def infer_run_commands(scan: dict[str, Any]) -> list[str]:
    cats = scan.get("categories", {})
    all_scripts = cats.get("shell_scripts", []) + cats.get("python_scripts", []) + cats.get("notebooks", [])
    lower_map = {p.lower(): p for p in all_scripts}

    for lower, path in lower_map.items():
        if lower.endswith("reproduce.sh"):
            return [f"bash {shell_quote(path)}"]

    if any("runners/stage1_prepare_data.sh" in lower for lower in lower_map):
        root_prefix = ""
        stage1 = next((p for lower, p in lower_map.items() if "runners/stage1_prepare_data.sh" in lower), None)
        if stage1:
            root_prefix = str(Path(stage1).parent)
        return [
            f"bash {shell_quote(str(Path(root_prefix) / 'stage1_prepare_data.sh'))}",
            f"bash {shell_quote(str(Path(root_prefix) / 'stage2_train_all.sh'))}",
            f"bash {shell_quote(str(Path(root_prefix) / 'stage3_infer_all.sh'))}",
            f"bash {shell_quote(str(Path(root_prefix) / 'stage4_consensus.sh'))}",
        ]

    for lower, path in lower_map.items():
        if lower.endswith("scripts/run_all.sh"):
            return [f"bash {shell_quote(path)}"]

    if any("magic_submission/scripts/launch_all_predicts.sh" in lower for lower in lower_map):
        return [
            "python Magic_submission/data_builders/build_afrie5_k5.py --k 3",
            "python Magic_submission/data_builders/build_fewshot_test.py",
            "python Magic_submission/data_builders/build_fewshot_test_k4.py",
            "python Magic_submission/data_builders/build_fewshot_test_k5.py",
            "python Magic_submission/data_builders/build_fewshot_test_k7.py",
            "python Magic_submission/scripts/build_v8_k5_fewshot.py",
            "python Magic_submission/scripts/build_v8_k7_fewshot.py",
            "bash Magic_submission/scripts/launch_all_predicts.sh",
            "python Magic_submission/scripts/build_ensemble.py",
        ]

    if any("submission_0.72/generate_rag_datasets.py" in lower for lower in lower_map):
        return [
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python generate_rag_datasets.py --train-csv data/Train.csv --test-csv data/Test.csv --val-csv data/Val.csv --n-shots 5 --out-dir out",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_14b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_14b_k5",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen3_32b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen3_32b_k5",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/qwen35_27b_k5.yaml --dataset-jsonl out/train_k5.jsonl --out-dir out/adapters/qwen35_27b_k5",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_14b_k5.yaml --adapters-root out/adapters/qwen3_14b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen3_32b_k5.yaml --adapters-root out/adapters/qwen3_32b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds",
            "cd submission_0.72 && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python vllm_inference.py --config configs/qwen35_27b_k5.yaml --adapters-root out/adapters/qwen35_27b_k5 --test-jsonl out/test_k5.jsonl --pred-dir out/preds",
            "cd submission_0.72 && python vote_exps.py --preds out/preds/*.csv --out submission.csv",
        ]

    entries = scan["entrypoint_candidates"]
    if not entries and scan["categories"]["notebooks"]:
        entries = scan["categories"]["notebooks"]
    if not entries:
        return ["echo 'No clear inference entry point detected.'; exit 2"]
    preferred = sorted(entries, key=lambda p: (0 if "reproduce" in p.lower() else 1, len(p)))[0]
    suffix = Path(preferred).suffix.lower()
    quoted = shell_quote(preferred)
    if suffix == ".sh":
        return [f"bash {quoted}"]
    if suffix == ".py":
        return [f"python {quoted}"]
    if suffix == ".ipynb":
        return [f"jupyter nbconvert --to notebook --execute {quoted} --output executed_{Path(preferred).name}"]
    return [f"echo 'Unsupported entry point type: {preferred}'; exit 2"]


def estimate_hardware(scan: dict[str, Any]) -> str:
    text = " ".join(scan.get("model_references", []) + scan["entrypoint_candidates"]).lower()
    text += " " + " ".join(scan["categories"].get("config_files", []))
    if "32b" in text:
        return "Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning."
    if "27b" in text or "26b" in text:
        return "Likely 48GB to 80GB GPU memory for inference, depending on quantization/vLLM settings."
    if "14b" in text:
        return "Likely 24GB to 48GB GPU memory for inference, depending on quantization."
    if "7b" in text or "8b" in text:
        return "Likely 16GB to 24GB GPU memory for inference."
    if scan.get("gpu_required_likely"):
        return "GPU required, memory requirement not inferable from static scan."
    return "GPU requirement unclear from static scan."


def decision_from_static(scan: dict[str, Any], leakage_concerns: bool, dependency_concerns: bool) -> str:
    stype = scan["submission_type"]
    if stype == "CONFLICT_OF_INTEREST":
        return "CONFLICT_OF_INTEREST"
    if stype in {"EMPTY_OR_INVALID", "PREDICTION_ONLY", "MODEL_ONLY"}:
        return "INCOMPLETE_OR_UNCLEAR"
    if stype == "FULL_REPRODUCIBLE_SOLUTION":
        return "REQUIRES_GPU_RUN" if scan.get("gpu_required_likely") else "STATIC_REVIEW_COMPLETE_RUNTIME_PENDING"
    if stype in {"CODE_ONLY", "NOTEBOOK_ONLY"}:
        return "REQUIRES_GPU_RUN" if scan.get("entrypoint_candidates") else "REQUIRES_CLARIFICATION"
    if dependency_concerns:
        return "REQUIRES_CLARIFICATION"
    return "REQUIRES_USER_PROVIDED_LOGS"


def simple_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    out = []
    for idx, row in enumerate(rows):
        out.append("| " + " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) + " |")
        if idx == 0:
            out.append("| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |")
    return "\n".join(out)


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width)) if text else ""
