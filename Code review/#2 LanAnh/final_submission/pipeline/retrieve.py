from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import click
import numpy as np
import pandas as pd


_LANG_BY_SUBSET_PAIRS: tuple[tuple[str, str], ...] = (
    ('Amh_Eth', 'Amharic'),
    ('Eng_Eth', 'English'),
    ('Eng_Gha', 'English'),
    ('Eng_Ken', 'English'),
    ('Eng_Uga', 'English'),
    ('Aka_Gha', 'Akan'),
    ('Lug_Uga', 'Luganda'),
    ('Swa_Ken', 'Swahili'),
)
LANG_BY_SUBSET: Mapping[str, str] = dict(_LANG_BY_SUBSET_PAIRS)

# Single instruction wrapper for the AfriE5 retriever.
RETRIEVER_PROMPT = (
    "Instruct: Surface passages that factually answer a sexual, reproductive or "
    "maternal-health question posed in a low-resource African language.\nQuery: "
)


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def retrieval(self) -> Path: return self.data / "retrieval"
    @property
    def encoder(self) -> Path: return self.root / "models" / "afrie5"

    def csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.data / f"{name}.csv").reset_index(drop=True)


def _build_encoder(path: Path):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(path), device="cuda", trust_remote_code=True)


def _embed(model, texts: Iterable[str], as_query: bool) -> np.ndarray:
    payload = [(RETRIEVER_PROMPT + str(t)) if as_query else str(t) for t in texts]
    return model.encode(
        payload, batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )


def _by_subset(pool: pd.DataFrame, queries: pd.DataFrame, encoder, k: int):
    result: dict[str, list[str]] = {}
    for subset in sorted(queries["subset"].unique()):
        ps = pool[pool["subset"] == subset].reset_index(drop=True)
        qs = queries[queries["subset"] == subset].reset_index(drop=True)
        if ps.empty or qs.empty:
            continue
        pe = _embed(encoder, ps["input"].tolist(), as_query=False)
        qe = _embed(encoder, qs["input"].tolist(), as_query=True)
        sim = qe @ pe.T
        for i, qrow in qs.iterrows():
            sim[i, ps["ID"].eq(qrow["ID"]).to_numpy()] = -np.inf
        top = np.argsort(-sim, axis=1)[:, :k]
        for i, qrow in qs.iterrows():
            result[qrow["ID"]] = [str(ps.iloc[int(j)]["output"]) for j in top[i]]
    return result


def compose_user_turn(question: str, subset: str, evidence: list[str]) -> str:
    """LanAnh's XML-flavoured user turn. Logically: language tag → instruction →
    wrapped evidence blocks → query → response anchor."""
    lang = LANG_BY_SUBSET.get(subset, subset)
    wrapped = "\n".join(
        f'<evidence id="{i+1}">{e}</evidence>' for i, e in enumerate(evidence)
    )
    return (
        f"You are a specialist assistant for maternal, sexual and reproductive "
        f"health questions posed in African low-resource languages. "
        f"Reply strictly in {lang}.\n\n"
        f"Use the wrapped <evidence> blocks below as the single source of truth: "
        f"copy their exact wording whenever it addresses the question, and add no "
        f"caveats, opinions or self-references.\n\n"
        f"{wrapped}\n\n"
        f"<query>{question}</query>\n\n"
        f"<response>"
    )


def _materialise(records: list[dict], dest: Path) -> int:
    with open(dest, "w") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


@click.command(help="Stage A — retrieve top-K passages via AfriE5 and write train/test JSONL.")
@click.option("--workspace", "ws_path", default="/srv/lananh", type=click.Path())
@click.option("--k", "top_k", type=int, default=3, show_default=True,
              help="number of passages to attach to each row")
def cli(ws_path, top_k):
    ws = Workspace(Path(ws_path))
    ws.retrieval.mkdir(parents=True, exist_ok=True)

    train_csv = ws.csv("Train")
    val_csv = ws.csv("Val")
    test_csv = ws.csv("Test")
    pool = pd.concat([train_csv, val_csv], ignore_index=True)
    click.echo(f"[A] TV pool = {len(pool)} | Test = {len(test_csv)}")

    encoder = _build_encoder(ws.encoder)

    t0 = time.time()
    tv_picks = _by_subset(pool, pool, encoder, top_k)
    click.echo(f"[A] TV → TV  retrieval ({time.time() - t0:.1f}s)")

    t0 = time.time()
    test_picks = _by_subset(pool, test_csv, encoder, top_k)
    click.echo(f"[A] TV → Test retrieval ({time.time() - t0:.1f}s)")

    train_records = []
    for _, r in pool.iterrows():
        ev = tv_picks.get(r["ID"]) or []
        if not ev:
            continue
        train_records.append({
            "ID": r["ID"], "subset": r["subset"],
            "messages": [
                {"role": "user", "content": compose_user_turn(r["input"], r["subset"], ev)},
                {"role": "assistant", "content": str(r["output"])},
            ],
        })
    n = _materialise(train_records, ws.retrieval / f"train_with_contexts_n{top_k}.jsonl")
    click.echo(f"[A] wrote train file: {n} rows")

    test_records = []
    for _, r in test_csv.iterrows():
        ev = test_picks.get(r["ID"]) or []
        if not ev:
            continue
        test_records.append({
            "ID": r["ID"], "subset": r["subset"],
            "messages": [
                {"role": "user", "content": compose_user_turn(r["input"], r["subset"], ev)},
            ],
        })
    n = _materialise(test_records, ws.retrieval / f"test_with_contexts_n{top_k}.jsonl")
    click.echo(f"[A] wrote test file: {n} rows")


if __name__ == "__main__":
    cli()
