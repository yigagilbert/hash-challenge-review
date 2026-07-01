#!/usr/bin/env python3
"""Build the RAG-context datasets shared by every run.

Reads the Zindi CSVs (columns ``ID, input, output, subset``; Test has no
``output``), retrieves k similar examples with AfriE5, and writes:

  train_k{K}.jsonl  -> {"messages": [system, user, assistant], "subset", "id"}
  test_k{K}.jsonl   -> {"id", "subset", "question", "retrieved": [[q, a], ...]}

Retrieval is model-agnostic, so this runs once and all runs reuse it.

    python generate_rag_datasets.py --train-csv data/Train.csv \
        --test-csv data/Test.csv --val-csv data/Val.csv --n-shots 3 --out-dir out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from prompt import build_messages
from retrieval import AfriE5Encoder, Corpus

ID, Q, A, SUB = "ID", "input", "output", "subset"


def _corpus(enc: AfriE5Encoder, df: pd.DataFrame) -> Corpus:
    ans = df[A].astype(str).tolist() if A in df else [""] * len(df)
    return enc.build_corpus(df[ID].astype(str), df[Q].astype(str), ans,
                            df[SUB].astype(str))


def _retrieved(enc, df, corpus, k, same_subset):
    if k == 0:
        return [[] for _ in range(len(df))]
    picks = enc.retrieve(df[ID].astype(str).tolist(), df[Q].astype(str).tolist(),
                         df[SUB].astype(str).tolist(), corpus, k, same_subset)
    return [[(corpus.questions[j], corpus.answers[j]) for j in idxs] for idxs in picks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True, type=Path)
    ap.add_argument("--test-csv", required=True, type=Path)
    ap.add_argument("--val-csv", type=Path, default=None)
    ap.add_argument("--n-shots", type=int, default=3)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--same-subset", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    enc = AfriE5Encoder()

    # --- train: retrieve from train (self-excluded) ---
    train = pd.read_csv(a.train_csv)
    train_corpus = _corpus(enc, train)
    tr_ctx = _retrieved(enc, train, train_corpus, a.n_shots, a.same_subset)
    fp = a.out_dir / f"train_k{a.n_shots}.jsonl"
    with fp.open("w", encoding="utf-8") as fh:
        for (_, row), ctx in zip(train.iterrows(), tr_ctx):
            rec = {"messages": build_messages(row[Q], row[SUB], ctx, str(row[A])),
                   "subset": row[SUB], "id": row.get(ID, "")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[rag] train rows: {len(train)} -> {fp.name}")

    # --- test: retrieve from train (+val) ---
    pool_frames = [train]
    if a.val_csv is not None:
        pool_frames.append(pd.read_csv(a.val_csv))
    test_corpus = _corpus(enc, pd.concat(pool_frames, ignore_index=True))
    test = pd.read_csv(a.test_csv)
    te_ctx = _retrieved(enc, test, test_corpus, a.n_shots, a.same_subset)
    fp = a.out_dir / f"test_k{a.n_shots}.jsonl"
    with fp.open("w", encoding="utf-8") as fh:
        for (_, row), ctx in zip(test.iterrows(), te_ctx):
            rec = {"id": row.get(ID, ""), "subset": row[SUB], "question": row[Q],
                   "retrieved": [[q, ans] for q, ans in ctx]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[rag] test rows:  {len(test)} -> {fp.name}")


if __name__ == "__main__":
    main()
