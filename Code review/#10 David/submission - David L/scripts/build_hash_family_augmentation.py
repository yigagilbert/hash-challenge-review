"""Cross-lingual hash-family augmentation.

The dataset's ID format is `ID_<TR|VL|TS>_<langCode>_<8charHex>`. The 8-char
hex hash represents a topic family — every val/test hash exists in train,
and many (lang, hash) tuples have siblings in OTHER languages of train. We
treat those siblings as topically parallel: same root concept, expressed
in a different language with possibly different specific framing.

Augmentation strategies built here:
  A. SAME-HASH IN-CONTEXT EXAMPLES — for each train row, retrieve same-hash
     siblings from OTHER subsets (cross-lingual). Use the sibling's (input,
     output) as in-context example. Tests: does cross-lingual topic context
     help the model learn a target-language answer?
  B. PARALLEL-PROMPT TRAINING — phrase a synthetic question that combines
     the target-language input with an English-translated cue from the
     sibling's English Q (when available). Skipped here as it requires MT.

Output: solution/outputs/sft_data/train_raft_xling.jsonl
  - 50% rows: target-language same-subset RAFT (k=1) [original RAFT-lite]
  - 30% rows: cross-lingual hash-family RAFT (k=2 from any language)
  - 20% rows: plain v1 format (no examples)

This file is GPU-free; pure CPU/disk work, safe to run alongside training.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data_prep import LANG_NAME, system_prompt as base_system_prompt

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"
SFT.mkdir(parents=True, exist_ok=True)

ID_RE = re.compile(r"^ID_(TR|VL|TS)_(.+)_([0-9A-F]{8})$")
SEED = 42

# Format mix.
P_SAME_LANG_RAFT = 0.50
P_XLING_RAFT = 0.30
P_PLAIN = 0.20


def parse_hash(s: str) -> tuple[str, str] | None:
    m = ID_RE.match(str(s))
    return (m.group(2), m.group(3)) if m else None


def truncate_at_chars(s: str, max_chars: int) -> str:
    s = (s or "").strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_period = cut.rfind(".")
    if last_period > max_chars // 2:
        return cut[: last_period + 1]
    return cut


def build_xling_messages(row: pd.Series, siblings: list[pd.Series]) -> list[dict]:
    """k examples drawn from OTHER subsets sharing the row's hash."""
    sys = base_system_prompt(row["subset"])
    target_lang = LANG_NAME.get(row["subset"], row["subset"])
    blocks = []
    for i, n in enumerate(siblings, 1):
        n_lang = LANG_NAME.get(n["subset"], n["subset"])
        nq = truncate_at_chars(str(n["input"]), 350)
        na = truncate_at_chars(str(n["output"]), 700)
        blocks.append(
            f"Example {i} ({n_lang}):\nQuestion: {nq}\nAnswer: {na}"
        )
    user_text = (
        "Below are reference Q&A pairs about the SAME health topic in "
        "OTHER languages. Use them only as background context for the "
        "topic; produce a fresh answer in "
        f"{target_lang} (do not translate the examples and do not copy "
        "their structure verbatim).\n\n"
        + "\n\n".join(blocks)
        + "\n\nNew question (in "
        + target_lang
        + "):\n"
        + str(row["input"]).strip()
    )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": str(row["output"]).strip()},
    ]


def build_same_lang_raft_messages(row: pd.Series, neighbor: pd.Series) -> list[dict]:
    """k=1 same-language RAFT (lighter than the v2 RAFT k=2)."""
    sys = base_system_prompt(row["subset"])
    lang = LANG_NAME.get(row["subset"], row["subset"])
    nq = truncate_at_chars(str(neighbor["input"]), 350)
    na = truncate_at_chars(str(neighbor["output"]), 700)
    user_text = (
        f"Here is one reference Q&A pair from a related health topic in {lang}. "
        "Use it as a stylistic guide; produce a fresh answer to the new "
        "question.\n\n"
        f"Example:\nQuestion: {nq}\nAnswer: {na}\n\n"
        "New question:\n" + str(row["input"]).strip()
    )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": str(row["output"]).strip()},
    ]


def build_plain_messages(row: pd.Series) -> list[dict]:
    sys = base_system_prompt(row["subset"])
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": str(row["input"]).strip()},
        {"role": "assistant", "content": str(row["output"]).strip()},
    ]


def per_subset_top1_neighbor(train: pd.DataFrame) -> dict[str, str]:
    """Same-subset top-1 retrieval (TF-IDF char-wb) for each train row."""
    nbr: dict[str, str] = {}
    for lang, sub in train.groupby("subset"):
        ids = sub["ID"].astype(str).values
        texts = sub["input"].astype(str).tolist()
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        X = vec.fit_transform(texts)
        sims = linear_kernel(X, X)
        # exclude self
        for i in range(len(ids)):
            sims[i, i] = -1.0
        top = sims.argmax(axis=1)
        for i, _id in enumerate(ids):
            nbr[_id] = ids[int(top[i])]
    return nbr


def main() -> None:
    random.seed(SEED)
    train = pd.read_csv(DATA / "Train.csv").dropna(subset=["input", "output"])
    train = train[
        train["input"].astype(str).str.strip().ne("")
        & train["output"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)
    print(f"Loaded {len(train)} train rows")

    # Index hash families: for each (hash) collect rows from each subset.
    hash_to_rows: dict[str, list[pd.Series]] = defaultdict(list)
    bad_ids = 0
    for _, r in train.iterrows():
        parsed = parse_hash(r["ID"])
        if parsed is None:
            bad_ids += 1
            continue
        hash_to_rows[parsed[1]].append(r)
    print(f"  {len(hash_to_rows)} distinct hashes; {bad_ids} unparseable IDs")
    sizes = [len(v) for v in hash_to_rows.values()]
    print(f"  rows-per-hash: mean={sum(sizes)/len(sizes):.1f}, max={max(sizes)}")

    print("Pre-computing same-subset top-1 TF-IDF neighbors ...")
    same_lang_top1 = per_subset_top1_neighbor(train)

    id_to_row = {str(r["ID"]): r for _, r in train.iterrows()}

    out_path = SFT / "train_raft_xling.jsonl"
    n_xling = n_same = n_plain = 0
    with out_path.open("w", encoding="utf-8") as f:
        for _, r in train.iterrows():
            parsed = parse_hash(r["ID"])
            roll = random.random()
            if roll < P_SAME_LANG_RAFT:
                # same-subset RAFT k=1
                neighbor_id = same_lang_top1.get(str(r["ID"]))
                if neighbor_id and neighbor_id in id_to_row:
                    msgs = build_same_lang_raft_messages(r, id_to_row[neighbor_id])
                    n_same += 1
                else:
                    msgs = build_plain_messages(r)
                    n_plain += 1
            elif roll < P_SAME_LANG_RAFT + P_XLING_RAFT:
                # cross-lingual hash-family RAFT
                if parsed is not None:
                    cohort = hash_to_rows[parsed[1]]
                    others = [s for s in cohort if str(s["ID"]) != str(r["ID"])
                              and s["subset"] != r["subset"]]
                    random.shuffle(others)
                    siblings = others[:2]
                else:
                    siblings = []
                if siblings:
                    msgs = build_xling_messages(r, siblings)
                    n_xling += 1
                else:
                    # Fall back to plain when no cross-lingual sibling exists.
                    msgs = build_plain_messages(r)
                    n_plain += 1
            else:
                msgs = build_plain_messages(r)
                n_plain += 1

            f.write(
                json.dumps(
                    {"ID": r["ID"], "subset": r["subset"], "messages": msgs},
                    ensure_ascii=False,
                )
                + "\n"
            )

    total = n_xling + n_same + n_plain
    print(f"\nWrote {total} rows -> {out_path}")
    print(f"  cross-lingual RAFT (k=2)  : {n_xling}  ({n_xling/total:.1%})")
    print(f"  same-subset RAFT (k=1)    : {n_same}  ({n_same/total:.1%})")
    print(f"  plain (no examples)       : {n_plain}  ({n_plain/total:.1%})")


if __name__ == "__main__":
    main()
