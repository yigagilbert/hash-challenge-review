"""EDA for the Zindi multilingual health QA challenge.

Profiles language balance, length distributions, ID-hash sharing across splits,
and exact-question overlap between Train/Val/Test.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ID_RE = re.compile(r"^ID_(TR|VL|TS)_(.+)_([0-9A-F]{8})$")


def parse_id(s: str) -> tuple[str, str, str] | tuple[None, None, None]:
    m = ID_RE.match(s)
    if not m:
        return None, None, None
    return m.group(1), m.group(2), m.group(3)


def load() -> dict[str, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "Train.csv")
    val = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")
    sub = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
    return {"train": train, "val": val, "test": test, "sub": sub}


def basic_summary(dfs: dict[str, pd.DataFrame]) -> None:
    print("=" * 70)
    print("BASIC SHAPES")
    print("=" * 70)
    for name, df in dfs.items():
        print(f"  {name:6s}  rows={len(df):>6d}  cols={list(df.columns)}")


def language_balance(dfs: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 70)
    print("LANGUAGE BALANCE (subset col)")
    print("=" * 70)
    for name in ["train", "val", "test"]:
        df = dfs[name]
        c = df["subset"].value_counts().sort_index()
        print(f"\n  [{name}]")
        for k, v in c.items():
            pct = v / len(df) * 100
            print(f"    {k:12s}  {v:>6d}  ({pct:5.1f}%)")


def length_stats(dfs: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 70)
    print("LENGTH STATS (chars and whitespace tokens)")
    print("=" * 70)
    for name in ["train", "val", "test"]:
        df = dfs[name].copy()
        df["q_chars"] = df["input"].astype(str).str.len()
        df["q_tokens"] = df["input"].astype(str).str.split().str.len()
        if "output" in df.columns:
            df["a_chars"] = df["output"].astype(str).str.len()
            df["a_tokens"] = df["output"].astype(str).str.split().str.len()

        print(f"\n  [{name}] overall")
        cols = [c for c in ["q_chars", "q_tokens", "a_chars", "a_tokens"] if c in df.columns]
        print(df[cols].describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())

        print(f"\n  [{name}] per-language median (chars / tokens)")
        for lang, g in df.groupby("subset"):
            qc, qt = g["q_chars"].median(), g["q_tokens"].median()
            ac = g["a_chars"].median() if "a_chars" in g.columns else float("nan")
            at = g["a_tokens"].median() if "a_tokens" in g.columns else float("nan")
            print(f"    {lang:12s}  Q {qc:>6.0f}c / {qt:>5.0f}t   A {ac:>6.0f}c / {at:>5.0f}t")


def hash_overlap(dfs: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 70)
    print("ID-HASH OVERLAP across splits")
    print("=" * 70)
    splits: dict[str, set] = {}
    for name in ["train", "val", "test"]:
        ids = dfs[name]["ID"].astype(str).tolist()
        parsed = [parse_id(x) for x in ids]
        bad = sum(1 for p in parsed if p[0] is None)
        if bad:
            print(f"  WARN: {bad} unparseable IDs in {name}")
        # (lang, hash) tuples capture sharing; just hash gives coarser overlap
        splits[name] = {(p[1], p[2]) for p in parsed if p[0] is not None}
        splits[name + "_h"] = {p[2] for p in parsed if p[0] is not None}

    print("\n  shared (lang, hash) tuples")
    print(f"    train ∩ val  : {len(splits['train'] & splits['val'])}  / val={len(splits['val'])}")
    print(f"    train ∩ test : {len(splits['train'] & splits['test'])}  / test={len(splits['test'])}")
    print(f"    val   ∩ test : {len(splits['val']   & splits['test'])}  / test={len(splits['test'])}")

    print("\n  shared hash-only (ignore language)")
    print(f"    train ∩ val  : {len(splits['train_h'] & splits['val_h'])}  / val={len(splits['val_h'])}")
    print(f"    train ∩ test : {len(splits['train_h'] & splits['test_h'])}  / test={len(splits['test_h'])}")
    print(f"    val   ∩ test : {len(splits['val_h']   & splits['test_h'])}  / test={len(splits['test_h'])}")


def exact_question_overlap(dfs: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 70)
    print("EXACT QUESTION OVERLAP")
    print("=" * 70)
    norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
    train_q = set(dfs["train"]["input"].astype(str).map(norm))
    val_q = set(dfs["val"]["input"].astype(str).map(norm))
    test_q = set(dfs["test"]["input"].astype(str).map(norm))
    print(f"  unique train Q : {len(train_q)}")
    print(f"  unique val   Q : {len(val_q)}")
    print(f"  unique test  Q : {len(test_q)}")
    print(f"  train ∩ val   exact : {len(train_q & val_q)}")
    print(f"  train ∩ test  exact : {len(train_q & test_q)}")
    print(f"  val   ∩ test  exact : {len(val_q & test_q)}")


def show_hash_examples(dfs: dict[str, pd.DataFrame]) -> None:
    """For a few hashes shared across splits, show the questions side-by-side."""
    print("\n" + "=" * 70)
    print("SAMPLE: questions sharing the same (lang,hash) across splits")
    print("=" * 70)
    train, val, test = dfs["train"], dfs["val"], dfs["test"]

    def to_lh(df):
        out = []
        for _id, q in zip(df["ID"], df["input"]):
            _, lang, h = parse_id(str(_id))
            if h is not None:
                out.append((lang, h, q))
        return out

    tr = {(l, h): q for l, h, q in to_lh(train)}
    vl = {(l, h): q for l, h, q in to_lh(val)}
    ts = {(l, h): q for l, h, q in to_lh(test)}

    common_all3 = set(tr) & set(vl) & set(ts)
    print(f"  (lang,hash) shared by all three splits: {len(common_all3)}")
    for key in list(common_all3)[:3]:
        print(f"\n  --- {key} ---")
        print(f"    TRAIN: {tr[key][:160]}")
        print(f"    VAL  : {vl[key][:160]}")
        print(f"    TEST : {ts[key][:160]}")


def main() -> None:
    dfs = load()
    basic_summary(dfs)
    language_balance(dfs)
    length_stats(dfs)
    hash_overlap(dfs)
    exact_question_overlap(dfs)
    show_hash_examples(dfs)


if __name__ == "__main__":
    main()
