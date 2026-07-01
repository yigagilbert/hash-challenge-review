"""Build RAFT-format training data: each train row gets top-k retrieved
Q&A from the same subset prepended as in-context examples. Half the rows
get the RAFT prompt format; the other half stay in the plain v1 format,
so the model learns to handle both at inference time.

Output: solution/outputs/sft_data/train_raft.jsonl

Retrieval recipe matches inference: TF-IDF char-wb (3,5) for Aka_Gha and
Lug_Uga, LaBSE for everything else. Self-exclusion is by exact ID match.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data_prep import LANG_NAME, system_prompt as base_system_prompt

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"
SFT.mkdir(parents=True, exist_ok=True)

TFIDF_SUBSETS = {"Aka_Gha", "Lug_Uga"}
TOP_K = 2
RAFT_RATIO = 0.5
SEED = 42


def topk_per_subset(df: pd.DataFrame, encoder: SentenceTransformer | None) -> dict[str, np.ndarray]:
    """Return {ID -> [top-K train IDs of same subset, excluding self]}."""
    out: dict[str, list[str]] = {}
    df = df.reset_index(drop=True)

    for lang, sub in df.groupby("subset"):
        ids = sub["ID"].astype(str).values
        texts = sub["input"].astype(str).tolist()

        if lang in TFIDF_SUBSETS:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=1, sublinear_tf=True)
            X = vec.fit_transform(texts)
            sims = (X @ X.T).toarray()
            print(f"  [{lang}] TF-IDF sims {sims.shape}")
        else:
            assert encoder is not None
            emb = encoder.encode(
                texts, batch_size=128, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            ).astype(np.float32)
            sims = emb @ emb.T
            print(f"  [{lang}] LaBSE sims {sims.shape}")

        np.fill_diagonal(sims, -np.inf)  # exclude self
        idx = np.argsort(-sims, axis=1)[:, :TOP_K]
        for i, _id in enumerate(ids):
            out[_id] = [ids[j] for j in idx[i]]
    return out


def build_messages(row: pd.Series, neighbors: list[pd.Series], use_rag: bool) -> list[dict]:
    sys = base_system_prompt(row["subset"])
    user_q = str(row["input"]).strip()
    answer = str(row["output"]).strip()

    if not use_rag or not neighbors:
        return [
            {"role": "system", "content": sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": answer},
        ]

    lang = LANG_NAME.get(row["subset"], row["subset"])
    blocks = []
    for i, n in enumerate(neighbors, 1):
        nq = str(n["input"]).strip()
        na = str(n["output"]).strip()
        blocks.append(f"Example {i}:\nQuestion: {nq}\nAnswer: {na}")
    user_text = (
        f"Here are reference Q&A pairs from related health topics in {lang}. "
        "Use them as a stylistic and factual guide, but produce a fresh "
        "answer to the new question — do not copy the examples verbatim.\n\n"
        + "\n\n".join(blocks)
        + "\n\nNew question:\n" + user_q
    )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer},
    ]


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    train = pd.read_csv(DATA / "Train.csv").dropna(subset=["input", "output"])
    train = train[
        train["input"].astype(str).str.strip().ne("")
        & train["output"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)
    print(f"Loaded {len(train)} train rows")

    print("Encoding train inputs (LaBSE) for non-TF-IDF subsets ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=device)

    print("Computing per-subset top-K neighbors ...")
    nbrs = topk_per_subset(train, encoder)
    del encoder
    torch.cuda.empty_cache()

    id_to_row = {str(r["ID"]): r for _, r in train.iterrows()}

    out_path = SFT / "train_raft.jsonl"
    n_raft = n_plain = 0
    with out_path.open("w", encoding="utf-8") as f:
        for _, r in train.iterrows():
            use_rag = random.random() < RAFT_RATIO
            neighbors = []
            if use_rag:
                for nid in nbrs.get(str(r["ID"]), []):
                    if nid in id_to_row:
                        neighbors.append(id_to_row[nid])
            messages = build_messages(r, neighbors, use_rag and bool(neighbors))
            row = {"ID": r["ID"], "subset": r["subset"], "messages": messages}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if use_rag and neighbors:
                n_raft += 1
            else:
                n_plain += 1

    print(f"\nWrote {n_raft + n_plain} rows -> {out_path}")
    print(f"  RAFT-format rows : {n_raft}")
    print(f"  Plain rows       : {n_plain}")


if __name__ == "__main__":
    main()
