#!/usr/bin/env python3
"""Token-agreement vote over the per-run prediction CSVs -> final submission.

    python vote_exps.py --preds out/preds/*.csv --out submission.csv

For each Test row there are N model predictions. A prediction is scored by how
many of its unique tokens are corroborated by at least ``--min-support`` of the
OTHER predictions; the top-scoring one is kept:

    score(i) = #{ tok in set(pred_i) : |{ j != i : tok in set(pred_j) }| >= s }

A token-level set-intersection vote: no scorer or embedding model is needed
(~1 ms a row) and it is robust on noisy low-resource text. Ties break toward the
prediction that is corroborated the most overall, then earliest in input order.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

_WORD = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> set[str]:
    return set(_WORD.findall(str(text).lower()))


def choose(predictions: list[str], min_support: int) -> int:
    sets = [tokens(p) for p in predictions]
    n = len(sets)
    best, best_key = 0, (-1, -1.0, 1)
    for i in range(n):
        others = [sets[j] for j in range(n) if j != i]
        hard = sum(1 for tk in sets[i] if sum(tk in s for s in others) >= min_support)
        soft = sum(sum(tk in s for s in others) for tk in sets[i])
        key = (hard, float(soft), -i)
        if key > best_key:
            best_key, best = key, i
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-support", type=int, default=2)
    a = ap.parse_args()

    frames = [pd.read_csv(p) for p in a.preds]
    ids = frames[0]["id"].astype(str).tolist()
    for f in frames:
        if f["id"].astype(str).tolist() != ids:
            raise ValueError("prediction CSVs disagree on id order")
    cols = [f["prediction"].astype(str).tolist() for f in frames]

    chosen, share = [], [0] * len(frames)
    for r in range(len(ids)):
        preds = [c[r] for c in cols]
        w = choose(preds, a.min_support)
        share[w] += 1
        chosen.append(preds[w])

    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ID": ids, "TargetRLF1": chosen, "TargetR1F1": chosen,
                  "TargetLLM": chosen}).to_csv(a.out, index=False)

    total = sum(share) or 1
    print(f"[vote] wrote {a.out}")
    for p, k in zip(a.preds, share):
        print(f"       {p.stem:<26} {k:5d}  ({100*k/total:.1f}%)")


if __name__ == "__main__":
    main()
