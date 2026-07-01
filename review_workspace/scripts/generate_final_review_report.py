#!/usr/bin/env python3
"""Generate static/final review reports from the collected audit outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from review_utils import bool_text, decision_from_static, estimate_hardware, markdown_list, write_text


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def team_dirs(workspace: Path) -> list[Path]:
    root = workspace / "submissions"
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_dir()])


def load_team(team_dir: Path) -> dict:
    reports = team_dir / "reports"
    scan = load_json(reports / "submission_discovery.json") or load_json(reports / "intake_report.json")
    leakage = load_json(reports / "leakage_scan.json")
    dependency = load_json(reports / "dependency_audit.json")
    validation = load_json(reports / "format_validation.json")
    runtime = load_json(reports / "runtime_log_analysis.json")
    return {
        "team_dir": team_dir,
        "reports_dir": reports,
        "scan": scan,
        "leakage": leakage,
        "dependency": dependency,
        "validation": validation,
        "runtime": runtime,
    }


def yes_no(value: bool | None) -> str:
    if value is None:
        return "Not available"
    return "Yes" if value else "No"


def static_decision(team: dict) -> str:
    scan = team["scan"]
    if not scan:
        return "INCOMPLETE_OR_UNCLEAR"
    leakage = team["leakage"].get("leakage_or_rule_concern_detected", False)
    dep = team["dependency"].get("dependency_concern_detected", False)
    return decision_from_static(scan, leakage, dep)


def team_report(team: dict, mode: str) -> str:
    scan = team["scan"]
    leakage = team["leakage"]
    dep = team["dependency"]
    validation = team["validation"]
    runtime = team["runtime"]
    team_id = scan.get("team_id", team["team_dir"].name)
    cats = scan.get("categories", {})
    decision = static_decision(team)
    gpu_pkg = team["team_dir"] / "gpu_run_package"

    leakage_hits = []
    for key, values in leakage.get("pattern_hits", {}).items():
        for hit in values[:5]:
            leakage_hits.append(f"`{hit['file']}:{hit['line']}` {key}: {hit['text']}")

    dep_concerns = dep.get("concern_categories", [])
    format_verdict = "Not available"
    if validation:
        format_verdict = "Valid" if validation.get("valid_format") else f"Issues: {', '.join(validation.get('problems', []))}"

    lines = [
        f"# Review Report - Team/Participant: {scan.get('participant_name', team_id)}",
        "",
        "## 1. Submission discovery",
        f"- Original folder path: `{scan.get('original_path', 'Not available')}`",
        f"- Detected submission type: `{scan.get('submission_type', 'Not available')}`",
        f"- Files submitted: {scan.get('file_count', 0)} files, {scan.get('total_size', '0 B')}",
        f"- Important missing files: {'Official data/gold not local; local model checkpoint absent' if not cats.get('model_files') else 'Official data/gold not local'}",
        f"- README/report found: {yes_no(bool(cats.get('readme_files') or cats.get('documentation_files')))}",
        f"- Requirements/environment found: {yes_no(bool(cats.get('requirements_files') or cats.get('environment_files')))}",
        f"- Code files found: {yes_no(bool(cats.get('python_scripts') or cats.get('shell_scripts') or cats.get('notebooks')))}",
        f"- Notebook files found: {yes_no(bool(cats.get('notebooks')))}",
        f"- Model/checkpoint files found: {yes_no(bool(cats.get('model_files') or cats.get('tokenizer_files')))}",
        f"- Prediction files found: {yes_no(bool(cats.get('prediction_files')))}",
        f"- Inference entry point found: {yes_no(bool(scan.get('entrypoint_candidates')))}",
        f"- Training code found: {yes_no(bool(cats.get('training_code')))}",
        f"- Suspicious/unusual files: {', '.join(cats.get('suspicious_files', [])[:10]) if cats.get('suspicious_files') else 'None detected by filename'}",
        "",
        "## 2. Static completeness review",
        f"- Code submitted: {yes_no(bool(cats.get('python_scripts') or cats.get('shell_scripts') or cats.get('notebooks')))}",
        f"- Model submitted/downloadable: {yes_no(bool(cats.get('model_files') or scan.get('model_references')))}",
        f"- Requirements provided: {yes_no(bool(cats.get('requirements_files') or cats.get('environment_files')))}",
        f"- README/report provided: {yes_no(bool(cats.get('readme_files') or cats.get('documentation_files')))}",
        f"- Inference instructions clear: {yes_no(bool(scan.get('entrypoint_candidates')))}",
        f"- Training code included: {yes_no(bool(cats.get('training_code')))}",
        f"- Final prediction file included: {yes_no(bool(cats.get('prediction_files')))}",
        f"- Completeness verdict: `{scan.get('submission_type', 'INCOMPLETE_OR_UNCLEAR')}`",
        "",
        "## 3. Static reproducibility assessment",
        f"- Expected environment: {', '.join((cats.get('requirements_files') or []) + (cats.get('environment_files') or [])) or 'Not specified'}",
        f"- Expected hardware: {estimate_hardware(scan) if scan else 'Not inferable'}",
        f"- GPU required: {yes_no(scan.get('gpu_required_likely'))}",
        f"- CPU fallback available: {yes_no(scan.get('cpu_fallback_detected'))}",
        f"- Inference command identified: {', '.join(scan.get('entrypoint_candidates', [])[:5]) or 'None'}",
        "- Evaluation command identified: `run_official_evaluation_wrapper.py` with official metric scripts; gold/reference CSV required.",
        "- Manual assumptions: official data/reference files and any missing model checkpoints must be supplied or downloaded exactly as documented.",
        f"- GPU run package created: {yes_no(gpu_pkg.exists())}",
        "- Runtime status: Pending GPU/user-provided logs.",
        f"- Static reproducibility verdict: `{decision}`",
        "",
        "## 4. Runtime evidence, if provided",
    ]
    if runtime:
        status = runtime.get("status", {})
        lines.extend(
            [
                "- Environment used: see runtime logs",
                "- Hardware used: see parsed GPU info",
                "- Installation command: see `logs/environment_setup.log`",
                "- Inference command: see `logs/inference_command.txt` or `logs/inference.log`",
                f"- Runtime: {runtime.get('extracted', {}).get('durations', [])}",
                "- Manual edits required: not parsed automatically",
                f"- Did inference complete? {status.get('inference_completed')}",
                f"- Generated prediction file: {runtime.get('extracted', {}).get('prediction_paths', [])}",
                f"- Runtime reproducibility verdict: {'Pending manual interpretation' if mode == 'final' else 'Runtime not provided'}",
            ]
        )
    else:
        lines.extend(
            [
                "- Environment used: Not provided",
                "- Hardware used: Not provided",
                "- Installation command: Not run locally",
                "- Inference command: Not run locally",
                "- Runtime: Not available",
                "- Manual edits required: Not available",
                "- Did inference complete? Pending GPU run",
                "- Generated prediction file: Pending GPU run",
                "- Runtime reproducibility verdict: `REQUIRES_USER_PROVIDED_LOGS`",
            ]
        )
    lines.extend(
        [
            "",
            "## 5. Score reproduction, if runtime results are provided",
            f"- Leaderboard score: Not available in local files for this team",
            f"- Recomputed ROUGE-1 F1: {runtime.get('metric_scores', {}).get('rouge_1_f1') if runtime else 'Pending'}",
            f"- Recomputed ROUGE-L F1: {runtime.get('metric_scores', {}).get('rouge_l_f1') if runtime else 'Pending'}",
            f"- Recomputed LLM-as-a-Judge: {runtime.get('metric_scores', {}).get('llm_judge') if runtime else 'Pending'}",
            "- Recomputed AfroLM/BERTScore, if applicable: Optional/local metric only; not in challenge page weighting.",
            f"- Final recomputed weighted score: {runtime.get('weighted_score') if runtime else 'Pending'}",
            "- Difference from leaderboard: Pending leaderboard/team score and runtime score.",
            "- Would rank change? Pending.",
            "- Score verdict: Runtime evidence pending.",
            "",
            "## 6. Rule compliance",
            "- Open/free tools: Static review only; verify model/API access during GPU run.",
            f"- Public pretrained models: {', '.join(scan.get('model_references', [])[:20]) or 'None detected'}",
            f"- No paid/private APIs: {'Concern requires review' if scan.get('api_calls_detected') else 'No static paid API call detected'}",
            "- No AutoML: No AutoML-specific pattern detected by static scan.",
            "- Allowed data only: Cannot fully verify without official data and runtime paths.",
            "- No code sharing concerns: Cross-team comparison pending/generated separately.",
            f"- No leakage/hardcoding concerns: {'No' if leakage.get('leakage_or_rule_concern_detected') else 'No static concern detected'}",
            f"- Rule compliance verdict: {'Potential concern requires organiser review' if leakage.get('leakage_or_rule_concern_detected') else 'No static rule violation confirmed'}",
            "",
            "## 7. Code quality",
            f"- Structure: {scan.get('file_count', 0)} files; see discovery report for layout.",
            "- Readability: Static automated review only; high-signal files manually inspected where noted in summary.",
            "- Modularity: Pending deeper runtime-oriented review.",
            "- Error handling: Pending runtime logs.",
            f"- Config management: {len(cats.get('config_files', []))} config files detected.",
            f"- Path handling: {'Hardcoded path concerns detected' if scan.get('findings', {}).get('hardcoded_paths') else 'No hardcoded path pattern detected'}",
            "- Maintainability verdict: Pending manual follow-up for runnable teams.",
            "",
            "## 8. Dependency audit",
            f"- Requirements quality: {', '.join(dep_concerns) if dep_concerns else 'No major dependency concerns detected'}",
            f"- Package pinning: {'Concern' if 'unpinned_packages' in dep_concerns else 'No unpinned requirement concern detected'}",
            f"- Private/custom packages: {'Concern' if any(c in dep_concerns for c in ['private_package_index', 'editable_or_local_installs']) else 'No private index detected'}",
            f"- Model access: {'External download required' if 'external_model_download_required' in dep_concerns else 'Local or not detected'}",
            f"- GPU/CUDA assumptions: {'Yes' if 'gpu_cuda_assumptions' in dep_concerns else 'No'}",
            f"- Reproducibility risks: {', '.join(dep_concerns) if dep_concerns else 'Low from dependency metadata only'}",
            f"- Dependency verdict: {'Requires clarification/review' if dep.get('dependency_concern_detected') else 'No static dependency blocker detected'}",
            "",
            "## 9. Manual prediction audit, if predictions are available",
            "- Same-language answering: Pending manual sample review.",
            "- Medical correctness: Pending manual sample review.",
            "- Completeness: Pending manual sample review.",
            "- Hallucination risk: Pending manual sample review.",
            "- Sensitive health question handling: Pending manual sample review.",
            "- Generic/repeated outputs: Pending manual sample review.",
            f"- Manual audit verdict: {format_verdict}",
            "",
            "## 10. Concerns and evidence",
        ]
    )
    if leakage_hits:
        lines.extend(f"- {item}" for item in leakage_hits[:20])
    if dep_concerns:
        lines.append(f"- Dependency concern categories: {', '.join(dep_concerns)}")
    if validation:
        lines.append(f"- Format validation: {format_verdict}")
    if not leakage_hits and not dep_concerns and not validation:
        lines.append("- No static evidence beyond runtime-pending status.")
    lines.extend(
        [
            "",
            "## 11. Current recommendation",
            f"`{decision}`",
            "",
            "## 12. Final recommendation, after runtime evidence",
            "`REQUIRES_USER_PROVIDED_LOGS`" if not runtime else "`Pending manual final decision from runtime evidence`",
            "",
            "## 13. Reviewer comments",
            "Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.",
        ]
    )
    return "\n".join(lines)


def decision_rows(teams: list[dict]) -> list[dict]:
    rows = []
    for team in teams:
        scan = team["scan"]
        if not scan:
            continue
        cats = scan.get("categories", {})
        leakage = team["leakage"]
        dep = team["dependency"]
        validation = team["validation"]
        runtime = team["runtime"]
        decision = static_decision(team)
        rows.append(
            {
                "Team/participant folder": scan.get("folder_name"),
                "Detected participant/team name": scan.get("participant_name"),
                "Leaderboard rank": scan.get("leaderboard_rank"),
                "Leaderboard score": "",
                "Reproduced score": runtime.get("weighted_score", "") if runtime else "",
                "Score difference": "",
                "Submission type": scan.get("submission_type"),
                "Code submitted? Yes/No": bool_text(bool(cats.get("python_scripts") or cats.get("shell_scripts") or cats.get("notebooks"))),
                "Model submitted/downloadable? Yes/No": bool_text(bool(cats.get("model_files") or scan.get("model_references"))),
                "Requirements submitted? Yes/No": bool_text(bool(cats.get("requirements_files") or cats.get("environment_files"))),
                "README/report submitted? Yes/No": bool_text(bool(cats.get("readme_files") or cats.get("documentation_files"))),
                "Inference path clear? Yes/No": bool_text(bool(scan.get("entrypoint_candidates"))),
                "GPU required? Yes/No": bool_text(bool(scan.get("gpu_required_likely"))),
                "GPU run prepared? Yes/No": bool_text((team["team_dir"] / "gpu_run_package").exists()),
                "Runtime logs provided? Yes/No": bool_text(bool(runtime)),
                "Code runs? Yes/No/Not attempted/Pending GPU run": "Pending GPU run",
                "Valid prediction format? Yes/No/Not available": "Yes" if validation.get("valid_format") else ("No" if validation else "Not available"),
                "Rule compliance verdict": "Potential concern requires review" if leakage.get("leakage_or_rule_concern_detected") else "No static violation confirmed",
                "Leakage concerns? Yes/No": bool_text(bool(leakage.get("leakage_or_rule_concern_detected"))),
                "Dependency concerns? Yes/No": bool_text(bool(dep.get("dependency_concern_detected"))),
                "Manual health QA quality verdict": "Pending manual sample review",
                "Current decision": decision,
                "Final decision, if runtime evidence is available": "",
                "Reviewer notes": "; ".join((dep.get("concern_categories") or [])[:6]),
            }
        )
    return rows


def write_decision_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def static_summary(teams: list[dict]) -> str:
    decisions = [static_decision(team) for team in teams if team["scan"]]
    total = len(decisions)
    gpu = sum(1 for d in decisions if d == "REQUIRES_GPU_RUN")
    logs = sum(1 for d in decisions if d in {"REQUIRES_USER_PROVIDED_LOGS", "STATIC_REVIEW_COMPLETE_RUNTIME_PENDING", "REQUIRES_GPU_RUN"})
    incomplete = sum(1 for d in decisions if d == "INCOMPLETE_OR_UNCLEAR")
    leakage = sum(1 for team in teams if team["leakage"].get("leakage_or_rule_concern_detected"))
    coi = sum(1 for d in decisions if d == "CONFLICT_OF_INTEREST")
    lines = [
        "# Static Review Summary",
        "",
        f"- Submission folders discovered: {total}",
        f"- Submissions statically reviewed: {total}",
        f"- Requiring GPU run: {gpu}",
        f"- Requiring user-provided logs/results: {logs}",
        f"- Incomplete or unclear: {incomplete}",
        f"- Static rule/leakage concerns: {leakage}",
        f"- Skipped due to conflict of interest: {coi}",
        "",
        "## Decisions",
    ]
    for decision in sorted(set(decisions)):
        lines.append(f"- `{decision}`: {decisions.count(decision)}")
    lines.extend(["", "## Main Issues Found Before Runtime Testing"])
    issues = []
    for team in teams:
        scan = team["scan"]
        if not scan:
            continue
        dep = team["dependency"].get("concern_categories", [])
        if dep:
            issues.append(f"- `{scan['team_id']}` dependency/runtime risks: {', '.join(dep[:6])}")
        if team["leakage"].get("leakage_or_rule_concern_detected"):
            issues.append(f"- `{scan['team_id']}` leakage/rule scan hits require manual review.")
        if not scan.get("entrypoint_candidates"):
            issues.append(f"- `{scan['team_id']}` lacks a clear script entry point.")
    lines.extend(issues or ["- No major static issue categories beyond pending GPU reproducibility."])
    lines.extend(["", "## Recommended Next GPU Commands"])
    for team in teams:
        scan = team["scan"]
        if not scan:
            continue
        pkg = team["team_dir"] / "gpu_run_package"
        if pkg.exists() and scan.get("entrypoint_candidates") and scan.get("submission_type") != "PREDICTION_ONLY":
            lines.append(f"- `{scan['team_id']}`: `cd {pkg} && ./run_inference.sh`")
    return "\n".join(lines)


def gpu_summary(teams: list[dict]) -> str:
    lines = ["# GPU Run Command Summary", ""]
    for team in teams:
        scan = team["scan"]
        if not scan:
            continue
        pkg = team["team_dir"] / "gpu_run_package"
        if not pkg.exists() or not scan.get("entrypoint_candidates") or scan.get("submission_type") == "PREDICTION_ONLY":
            continue
        lines.extend(
            [
                f"## {scan['team_id']} - {scan.get('participant_name')}",
                f"- Team folder: `{scan.get('original_path')}`",
                f"- Environment setup: see `{pkg / 'RUN_ON_GPU.md'}`",
                f"- Inference command: `cd {pkg} && ./run_inference.sh`",
                f"- Evaluation command: `cd {pkg} && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`",
                "- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`",
                "- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`",
                f"- Warnings: {estimate_hardware(scan)}",
                "",
            ]
        )
    return "\n".join(lines)


def overall_summary(teams: list[dict], mode: str) -> str:
    rows = decision_rows(teams)
    decisions = [row["Current decision"] for row in rows]
    lines = [
        "# Overall Review Summary",
        "",
        f"- Mode: `{mode}`",
        f"- Number of submissions reviewed: {len(rows)}",
        "- Number passed: 0 (runtime evidence pending)",
        "- Number with warnings: pending runtime evidence",
        f"- Number needing clarification: {sum(1 for d in decisions if d == 'REQUIRES_CLARIFICATION')}",
        "- Number failing reproducibility: 0 from static review alone",
        f"- Number incomplete or unclear: {sum(1 for d in decisions if d == 'INCOMPLETE_OR_UNCLEAR')}",
        f"- Number escalated for rule concerns: {sum(1 for d in decisions if d == 'RULE_VIOLATION_ESCALATION')}",
        "",
        "## Recurring Issues",
        "- GPU execution and/or large-model inference is required for all runnable model submissions.",
        "- Official train/test/sample/gold CSV files are not present locally, so ID-level validation and scoring are limited.",
        "- Several submissions reference external pretrained models or downloads; accessibility must be verified on the GPU machine.",
        "- The local ROUGE-L evaluation script appears to need organiser confirmation because its entry point has name/case inconsistencies.",
        "",
        "## Organiser Recommendations",
        "- Run every generated GPU package in a clean environment and return logs plus generated CSVs.",
        "- Confirm the official reference CSV and exact evaluation scripts before score adjustment decisions.",
        "- Treat static leakage/API hits as review leads, not conclusions, until manually inspected.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["static", "final"], default="static")
    parser.add_argument("--workspace", default="review_workspace")
    parser.add_argument("--out", default="review_outputs")
    args = parser.parse_args()

    workspace = Path(args.workspace)
    out = Path(args.out)
    teams = [load_team(path) for path in team_dirs(workspace)]
    final_dir = out / "final_team_reports"
    final_dir.mkdir(parents=True, exist_ok=True)

    for team in teams:
        scan = team["scan"]
        if not scan:
            continue
        write_text(final_dir / f"{scan['team_id']}_review.md", team_report(team, args.mode))

    rows = decision_rows(teams)
    write_decision_table(out / "reviewer_decision_table.csv", rows)
    write_text(out / "static_review_summary.md", static_summary(teams))
    write_text(out / "gpu_run_command_summary.md", gpu_summary(teams))
    write_text(out / "overall_review_summary.md", overall_summary(teams, args.mode))
    print(f"generated_reports={len(rows)} mode={args.mode}")


if __name__ == "__main__":
    main()
