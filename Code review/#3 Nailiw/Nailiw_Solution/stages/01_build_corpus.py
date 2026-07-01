#!/usr/bin/env python3
"""Stage 01 — build the training corpus from MSRH train + Wikipedia evidence.

Reads Zindi-supplied ``Train.csv`` / ``Test.csv`` / ``Wikipedia.csv`` and emits a
single JSONL of OpenAI-style {messages: [...]} rows that downstream stages
consume directly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

import pandas as pd
import typer
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.prompts import PromptBuilder, PromptBundle  # noqa: E402


app = typer.Typer(add_completion=False)
log = Console()


SYSTEM_TEMPLATE = (
    "You are a medical question-answering assistant for low-resource African "
    "languages. Respect the language requested by the user and stay within the "
    "evidence supplied."
)


def _passages_for(row: pd.Series, wiki: dict[str, str]) -> list[str]:
    raw = str(row.get("retrieved_ids", "")).strip()
    if not raw:
        return []
    return [wiki[i] for i in raw.split("|") if i in wiki][:8]


def _iter_messages(train: pd.DataFrame, wiki: dict[str, str]) -> Iterator[dict]:
    builder = PromptBuilder()
    for _, row in train.iterrows():
        passages = _passages_for(row, wiki)
        bundle = PromptBundle(
            question=row["Question"],
            subset=row["subset"],
            sources=passages,
        )
        yield {
            "messages": [
                {"role": "system", "content": SYSTEM_TEMPLATE},
                {"role": "user", "content": builder.build(bundle)},
                {"role": "assistant", "content": row["Answer"]},
            ],
            "subset": row["subset"],
            "id": row.get("id", ""),
        }


@app.command()
def main(
    train_csv: Path = typer.Option(..., help="Path to MSRH Train.csv"),
    wiki_csv: Path = typer.Option(..., help="Path to MSRH Wikipedia.csv"),
    out_jsonl: Path = typer.Option(..., help="Where to write the merged JSONL"),
) -> None:
    log.print(f"[bold]Stage 01[/bold] reading train={train_csv} wiki={wiki_csv}")
    df_train = pd.read_csv(train_csv)
    df_wiki = pd.read_csv(wiki_csv)
    wiki = dict(zip(df_wiki["id"].astype(str), df_wiki["text"].astype(str)))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        n = 0
        for row in _iter_messages(df_train, wiki):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    log.print(f"[green]wrote {n} rows[/green] → {out_jsonl}")


if __name__ == "__main__":
    app()
