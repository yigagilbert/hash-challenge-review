"""Test if hash-anchored retrieval beats current hybrid retrieval.

For each val row, look up the train row with the matching hash.
- If same language: directly use its `output` as the prediction.
- If different language: skip (would need translation).

Compare per-subset ROUGE of:
  A) hash_same_lang_only — use hash sibling when same-lang exists, else fallback
                            to current hybrid retrieval
  B) v1_ensemble — current best floor
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from eval_rouge import evaluate

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
SUB = DATA / "solution" / "submissions"

ID_RE = re.compile(r"^ID_(TR|VL|TS)_(.+)_([0-9A-F]{8})$")


def split_id(s: str):
    m = ID_RE.match(str(s))
    return (m.group(1), m.group(2), m.group(3)) if m else (None, None, None)


def main() -> None:
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    hyb = pd.read_csv(OUT / "val_pred_hybrid_tfidf_labse_per_lang.csv")
    ens = pd.read_csv(OUT / "val_pred_v1_ensemble.csv")

    train["_hash"] = train["ID"].astype(str).map(lambda s: split_id(s)[2])
    train["_lang"] = train["subset"]

    # Build (lang, hash) -> train row index for fast lookup.
    by_lh: dict[tuple[str, str], int] = {}
    for i, r in train.iterrows():
        by_lh[(r["_lang"], r["_hash"])] = i

    # Per val row: same-lang hash sibling answer if exists, else fallback to hybrid pred.
    hyb_pred_by_id = dict(zip(hyb["ID"].astype(str), hyb["pred"].astype(str)))
    ens_pred_by_id = dict(zip(ens["ID"].astype(str), ens["pred"].astype(str)))

    n_same_lang = 0
    n_xling = 0
    rows = []
    for _, r in val.iterrows():
        _, lang, h = split_id(str(r["ID"]))
        sibling_idx = by_lh.get((lang, h))
        if sibling_idx is not None:
            n_same_lang += 1
            hash_pred = str(train.loc[sibling_idx, "output"])
        else:
            n_xling += 1
            hash_pred = ""  # no same-lang sibling
        rows.append(
            {
                "ID": r["ID"],
                "subset": r["subset"],
                "output": r["output"],
                "hyb_pred": hyb_pred_by_id.get(str(r["ID"]), ""),
                "ens_pred": ens_pred_by_id.get(str(r["ID"]), ""),
                "hash_same_lang_pred": hash_pred,
                "has_same_lang_sibling": sibling_idx is not None,
            }
        )
    df = pd.DataFrame(rows)

    print(f"Val rows with same-lang hash sibling : {n_same_lang} / {len(df)} = {n_same_lang/len(df):.1%}")
    print(f"Val rows w/ only cross-lang sibling   : {n_xling} / {len(df)}")

    # Combined: use hash-anchor when available, else hybrid.
    df["combined_pred"] = [
        h if h else b for h, b in zip(df["hash_same_lang_pred"], df["hyb_pred"])
    ]
    # Also: use hash-anchor when available, else v1 ensemble.
    df["combined_ens_pred"] = [
        h if h else b for h, b in zip(df["hash_same_lang_pred"], df["ens_pred"])
    ]

    print("\n=== Hybrid retrieval (current floor) ===")
    rep_h = evaluate(df, df["hyb_pred"].fillna("").astype(str).tolist())
    print(rep_h)
    print("\n=== v1 ensemble (current best) ===")
    rep_e = evaluate(df, df["ens_pred"].fillna("").astype(str).tolist())
    print(rep_e)
    print("\n=== Hash-same-lang OR hybrid ===")
    rep_c = evaluate(df, df["combined_pred"].fillna("").astype(str).tolist())
    print(rep_c)
    print("\n=== Hash-same-lang OR v1 ensemble ===")
    rep_ce = evaluate(df, df["combined_ens_pred"].fillna("").astype(str).tolist())
    print(rep_ce)

    # Restrict to the 17% with same-lang sibling — the segment where hash-anchor applies.
    sub = df[df["has_same_lang_sibling"]].copy()
    print(f"\n=== Hash-anchor segment only ({len(sub)} rows) ===")
    print("  hash-anchor:")
    rep_h_s = evaluate(sub, sub["hash_same_lang_pred"].astype(str).tolist())
    print(rep_h_s)
    print("\n  hybrid retrieval on same rows:")
    rep_b_s = evaluate(sub, sub["hyb_pred"].fillna("").astype(str).tolist())
    print(rep_b_s)


if __name__ == "__main__":
    main()
