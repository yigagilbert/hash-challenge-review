"""Compare retrievers for the HIGH-DUPLICATION subsets where the exact gold
answer sits in train (Eng_Uga 90%, Eng_Ken/Lug_Uga/Swa_Ken 88%, Eng_Eth 49%).

For these, the task is: given a val question, find the train question whose
answer == the gold answer. Better question embeddings -> closer to the ~0.88
oracle ceiling.

Strategies per model:
  - top1: answer of the single nearest train question.
  - vote: among top-k nearest train questions, pick the answer with the highest
    sum of similarities (robust when answers are clustered/duplicated).

Models: LaBSE, intfloat/multilingual-e5-large, BAAI/bge-m3.
e5 needs 'query: ' / 'passage: ' prefixes; bge-m3 and LaBSE do not.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"

# default: the subsets where the gold answer is verbatim in train
HIGH_DUP = ["Eng_Uga", "Eng_Ken", "Lug_Uga", "Swa_Ken", "Eng_Eth"]

MODELS = {
    "labse": ("sentence-transformers/LaBSE", "", ""),
    "e5": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "bgem3": ("BAAI/bge-m3", "", ""),
}


def encode(model, texts, prefix, bs=128):
    if prefix:
        texts = [prefix + t for t in texts]
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def retrieve(tr_emb, q_emb, tr_answers, k):
    """Return (top1_preds, vote_preds) for each query."""
    sims = q_emb @ tr_emb.T  # nq x nt
    k = min(k, sims.shape[1])
    topk = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    top1, vote = [], []
    for i in range(sims.shape[0]):
        idx = topk[i]
        order = np.argsort(-sims[i, idx])
        idx = idx[order]
        s = sims[i, idx]
        top1.append(tr_answers[idx[0]])
        # weighted vote over identical answers
        acc = defaultdict(float)
        for j, a in zip(idx, s):
            acc[tr_answers[j]] += a
        vote.append(max(acc.items(), key=lambda kv: kv[1])[0])
    return top1, vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["labse", "e5", "bgem3"])
    ap.add_argument("--subsets", nargs="+", default=HIGH_DUP)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}  # (model, strat) -> per-subset {subset: (r1,rl,n)}
    for mname in args.models:
        repo, qpre, ppre = MODELS[mname]
        print(f"\n##### Loading {mname} ({repo}) #####", flush=True)
        model = SentenceTransformer(repo, device=device)
        for s in args.subsets:
            tr = train[train.subset == s].reset_index(drop=True)
            vq = val[val.subset == s].reset_index(drop=True)
            tr_ans = tr["output"].astype(str).to_numpy()
            t0 = time.time()
            tr_emb = encode(model, tr["input"].astype(str).tolist(), ppre)
            q_emb = encode(model, vq["input"].astype(str).tolist(), qpre)
            top1, vote = retrieve(tr_emb, q_emb, tr_ans, args.k)
            refs = vq["output"].astype(str).tolist()
            for strat, preds in [("top1", top1), ("vote", vote)]:
                r1, rl = score_pairs(refs, preds)
                results[(mname, strat, s)] = (r1.mean(), rl.mean(), len(vq))
            t1 = time.time()
            print(f"  {s:8s} n={len(vq):4d} "
                  f"top1 R1={results[(mname,'top1',s)][0]:.3f}/RL={results[(mname,'top1',s)][1]:.3f}  "
                  f"vote R1={results[(mname,'vote',s)][0]:.3f}/RL={results[(mname,'vote',s)][1]:.3f}  "
                  f"({t1-t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    # summary table: best strat per (model, subset) by proxy
    print("\n\n================ SUMMARY (proxy=(R1+RL)/2) ================")
    print(f"{'subset':8s} " + "  ".join(f"{m:>14s}" for m in args.models))
    for s in args.subsets:
        cells = []
        for m in args.models:
            best = max(
                (0.5 * (results[(m, st, s)][0] + results[(m, st, s)][1]), st)
                for st in ("top1", "vote"))
            cells.append(f"{best[0]:.3f}({best[1]})")
        print(f"{s:8s} " + "  ".join(f"{c:>14s}" for c in cells))


if __name__ == "__main__":
    main()
