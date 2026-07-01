#!/usr/bin/env python3
"""Inspect one participant/team submission folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from review_utils import make_intake_markdown, scan_submission, write_json, write_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True, help="Original participant/team folder")
    parser.add_argument("--out", required=True, help="Reports output directory")
    args = parser.parse_args()

    submission = Path(args.submission).resolve()
    out = Path(args.out)
    scan = scan_submission(submission)
    md = make_intake_markdown(scan)

    write_json(out / "submission_discovery.json", scan)
    write_text(out / "submission_discovery.md", md)
    write_json(out / "intake_report.json", scan)
    write_text(out / "intake_report.md", md)

    print(f"{scan['team_id']} {scan['submission_type']} files={scan['file_count']} size={scan['total_size']}")


if __name__ == "__main__":
    main()
