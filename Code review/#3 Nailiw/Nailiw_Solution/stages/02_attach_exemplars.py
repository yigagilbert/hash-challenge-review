#!/usr/bin/env python3
"""Stage 02 — attach in-context exemplars (N shots) to an existing JSONL.

Operates over an already-built Stage-01 JSONL and a pool of (Q, A) exemplar
candidates. Picks the top-N by AfriE5 cosine similarity inside the same subset
(matches inference-time retrieval) and rewrites the user turn.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.prompts import PromptBuilder, PromptBundle  # noqa: E402
from lib.retrieval import AfriE5Encoder, EncodedCorpus, TopKSelector  # noqa: E402


app = typer.Typer(add_completion=False)
log = Console()


def _strip_user(turn: str) -> tuple[str, list[str]]:
    """Recover (question, sources) from a Stage-01 rendered user turn."""

    # Conservative: split on the two Markdown anchors we always emit.
    question = ""
    sources: list[str] = []
    if "## Sources" in turn:
        _, tail = turn.split("## Sources", 1)
        if "## User question" in tail:
            src_block, q_tail = tail.split("## User question", 1)
            for line in src_block.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                if line[0].isdigit() and "." in line:
                    sources.append(line.split(".", 1)[1].strip())
            question = q_tail.split("## Answer", 1)[0].strip()
    return question, sources


@app.command()
def main(
    in_jsonl: Path = typer.Option(...),
    out_jsonl: Path = typer.Option(...),
    pool_csv: Path = typer.Option(..., help="Train.csv used as exemplar pool"),
    n_shots: int = typer.Option(..., help="0 disables exemplars"),
    encoder_id: str = typer.Option("McGill-NLP/AfriE5-Large-instruct"),
) -> None:
    log.print(f"[bold]Stage 02[/bold] attaching N={n_shots} exemplars")
    if n_shots == 0:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_bytes(in_jsonl.read_bytes())
        log.print("N=0 → passthrough copy")
        return

    pool = pd.read_csv(pool_csv)
    encoder = AfriE5Encoder(model_id=encoder_id)
    log.print("encoding exemplar pool…")
    pool_vecs = encoder.encode(pool["Question"].astype(str).tolist())

    rows = [json.loads(line) for line in in_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries: list[str] = []
    subsets: list[str] = []
    parsed: list[tuple[str, list[str], str]] = []
    for row in rows:
        user = row["messages"][1]["content"]
        question, sources = _strip_user(user)
        queries.append(question)
        subsets.append(row["subset"])
        parsed.append((question, sources, row["subset"]))

    log.print("encoding queries…")
    q_vecs = encoder.encode(queries)
    selector = TopKSelector(
        corpus=EncodedCorpus(
            ids=pool.index.astype(str).tolist(),
            matrix=pool_vecs,
        ),
        subsets=pool["subset"].astype(str).tolist(),
    )
    picks = selector.pick(q_vecs, k=n_shots, query_subsets=subsets)

    builder = PromptBuilder()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row, (question, sources, subset), idxs in zip(rows, parsed, picks):
            exemplars = [
                (str(pool.iloc[j]["Question"]), str(pool.iloc[j]["Answer"]))
                for j in idxs
            ]
            new_user = builder.build(
                PromptBundle(
                    question=question,
                    subset=subset,
                    sources=sources,
                    exemplars=exemplars,
                )
            )
            row["messages"][1]["content"] = new_user
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.print(f"[green]done[/green] → {out_jsonl}")


if __name__ == "__main__":
    app()
