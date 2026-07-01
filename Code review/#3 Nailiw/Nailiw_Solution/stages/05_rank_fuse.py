#!/usr/bin/env python3
"""Stage 05 — fuse per-cand CSVs into the final submission.

Reads N candidate prediction CSVs (one per recipe), aligns them by ``id``,
applies the chrF/RRF rank fusion in lib.rankfuse, and writes ``submission.csv``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.rankfuse import RankFusion  # noqa: E402


app = typer.Typer(add_completion=False)
log = Console()


def _load_aligned(paths: list[Path]) -> tuple[list[str], list[list[str]]]:
    frames = [pd.read_csv(p) for p in paths]
    base_ids = frames[0]["id"].astype(str).tolist()
    aligned: list[list[str]] = []
    for ids in (df["id"].astype(str).tolist() for df in frames):
        if ids != base_ids:
            raise ValueError("candidate CSVs disagree on id order")
    for row_idx in range(len(base_ids)):
        aligned.append([str(df["prediction"].iloc[row_idx]) for df in frames])
    return base_ids, aligned


@app.command()
def main(
    cand_csvs: list[Path] = typer.Option(..., help="Per-cand CSV paths"),
    out_csv: Path = typer.Option(...),
    diag_json: Path = typer.Option(None, help="Optional diagnostics output"),
) -> None:
    log.print(f"[bold]Stage 05[/bold] fusing {len(cand_csvs)} candidates")
    ids, predictions_per_row = _load_aligned(cand_csvs)

    fusion = RankFusion()
    result = fusion.fuse(predictions_per_row)
    chosen = [predictions_per_row[i][w] for i, w in enumerate(result.row_winners)]

    pd.DataFrame({"id": ids, "prediction": chosen}).to_csv(out_csv, index=False)
    log.print(f"[green]wrote[/green] {out_csv}")

    table = Table("cand_index", "source_csv", "picks", title="RRF pick share")
    for i, p in enumerate(cand_csvs):
        table.add_row(str(i), p.name, str(result.picks_per_cand.get(i, 0)))
    log.print(table)

    if diag_json:
        diag_json.parent.mkdir(parents=True, exist_ok=True)
        diag_json.write_text(
            json.dumps(
                {
                    "candidates": [p.name for p in cand_csvs],
                    "picks_per_cand": dict(result.picks_per_cand),
                    "n_rows": len(ids),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    app()
