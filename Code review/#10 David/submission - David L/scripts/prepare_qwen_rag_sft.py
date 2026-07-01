"""Build SFT data for Qwen2.5 QLoRA in the EXACT format used at inference by
exp_rag_strongmodel.py: k=3 retrieved same-subset Q&A few-shot + per-question
word-budget hint, completion = gold answer.

Train rows use leave-one-out retrieval (self excluded). Val rows use plain
train retrieval (same as inference).

Subsets: the generation-plausible ones (gen wins or is close on val).

Outputs: sft_data/train_qwen_rag.jsonl, sft_data/val_qwen_rag.jsonl
   each line: {"messages": [{role: system}, {role: user}, {role: assistant}]}
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp_rag_strongmodel import LANG_NAME, TFIDF_SUBSETS, build_prompt, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"
SUBSETS = ["Aka_Gha", "Eng_Gha", "Amh_Eth", "Eng_Eth"]
K = 3
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def budget_of(examples):
    lens = [len(WORD_RE.findall(a)) for _, a in examples]
    return int(round(float(np.mean(lens)) / 5.0) * 5) or 5


def rows_for(queries, tr, idx_mat, loo):
    out = []
    trq = tr["input"].astype(str).to_numpy()
    tra = tr["output"].astype(str).to_numpy()
    for i in range(len(queries)):
        cand = [j for j in idx_mat[i] if not (loo and j == i)][:K]
        ex = [(trq[j], tra[j]) for j in cand]
        lang = LANG_NAME[queries.iloc[i]["subset"]]
        sys, user = build_prompt(lang, ex, str(queries.iloc[i]["input"]), budget_of(ex))
        out.append({"messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": user},
            {"role": "assistant", "content": str(queries.iloc[i]["output"])},
        ]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=SUBSETS)
    ap.add_argument("--suffix", default="qwen_rag")
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=dev)

    tr_rows, vl_rows = [], []
    for s in args.subsets:
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        use_tfidf = s in TFIDF_SUBSETS
        tin = tr["input"].astype(str).tolist()
        # LOO for train: take K+1 then drop self
        idx_tr = topk_indices(tin, tin, K + 1, encoder, use_tfidf)
        idx_vl = topk_indices(tin, vq["input"].astype(str).tolist(), K, encoder, use_tfidf)
        tr_rows += rows_for(tr, tr, idx_tr, loo=True)
        vl_rows += rows_for(vq, tr, idx_vl, loo=False)
        print(f"{s}: train {len(tr)}, val {len(vq)}", flush=True)

    rng = np.random.RandomState(42)
    rng.shuffle(tr_rows)
    with open(SFT / f"train_{args.suffix}.jsonl", "w") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(SFT / f"val_{args.suffix}.jsonl", "w") as f:
        for r in vl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(tr_rows)} train / {len(vl_rows)} val rows (suffix {args.suffix})")


if __name__ == "__main__":
    main()
