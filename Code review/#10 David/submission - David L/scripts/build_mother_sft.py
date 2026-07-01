"""Augment the Eng_Gha SFT data with the MOTHER maternal-health QA pairs.

MOTHER (501 English {question, answer} pairs, CC0, doi:10.7910/DVN/EZLCH3) has
answer length (~66 words median) matching Eng_Gha golds (~70) and is on-domain
(maternal/SRH). We add each MOTHER pair as an extra Eng_Gha-style training
example in the EXACT RAG format used at inference: k=3 few-shot retrieved from
the real Eng_Gha TRAIN pool (LaBSE) + word-budget hint, completion = MOTHER
answer. This injects more English maternal QA without touching the other
subsets.

Output: sft_data/train_qwen_rag_mother.jsonl = train_qwen_rag.jsonl + 501
MOTHER rows (reshuffled, seed 42). val file is unchanged (reuse val_qwen_rag).

Usage:
  MKL_THREADING_LAYER=GNU python build_mother_sft.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from exp_rag_strongmodel import LANG_NAME, build_prompt, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"
MOTHER = DATA / "solution" / "data_external" / "MOTHER" / "mother_qa_pairs.json"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
K = 3


def budget_of(examples):
    lens = [len(WORD_RE.findall(a)) for _, a in examples]
    return int(round(float(np.mean(lens)) / 5.0) * 5) or 5


def main():
    pairs = json.loads(MOTHER.read_text())
    mq = [str(p["question"]) for p in pairs]
    ma = [str(p["answer"]) for p in pairs]

    train = pd.read_csv(DATA / "Train.csv")
    tr = train[train.subset == "Eng_Gha"].reset_index(drop=True)
    trq = tr["input"].astype(str).to_numpy()
    tra = tr["output"].astype(str).to_numpy()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=dev)
    # retrieve k=3 Eng_Gha train few-shot for each MOTHER question (LaBSE; Eng_Gha is dense)
    idx = topk_indices(trq.tolist(), mq, K, encoder, False)

    lang = LANG_NAME["Eng_Gha"]
    mother_rows = []
    for i in range(len(pairs)):
        ex = [(trq[j], tra[j]) for j in idx[i][:K]]
        sys, user = build_prompt(lang, ex, mq[i], budget_of(ex))
        mother_rows.append({"messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ma[i]},
        ]})

    base = [json.loads(l) for l in (SFT / "train_qwen_rag.jsonl").read_text().splitlines()]
    combined = base + mother_rows
    rng = np.random.RandomState(42)
    rng.shuffle(combined)
    out = SFT / "train_qwen_rag_mother.jsonl"
    with open(out, "w") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(base)} base + {len(mother_rows)} MOTHER = {len(combined)} rows")


if __name__ == "__main__":
    main()
