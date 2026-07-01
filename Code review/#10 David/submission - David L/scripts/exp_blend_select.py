"""Blended candidate selection: retrieval score + cross-encoder rerank + MBR
consensus, grid-searched per subset on val.

Per subset:
  1. Candidates: top-C train rows per val query from a configurable source
     (e5 | bge | fused = e5+bge+tfidf row-norm sum).  Embeddings cached.
  2. Score matrices over candidates (all row-normalised to 0..1):
       R = retrieval source score
       X = bge-reranker-v2-m3 (query, cand_question) score
       U = MBR utility (retrieval-weighted unigram-F1 vs other candidate answers)
  3. Grid-search weights (wr, wx, wu) on a 0.1 simplex; report best blend and
     the per-strategy singles.

Usage:
  python exp_blend_select.py --subsets Eng_Uga Eng_Ken Swa_Ken Lug_Uga --cand 20
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_rouge import score_pairs
from exp_mbr_select import (cached_emb, fused_candidates, norm_rows, toks,
                            unigram_f1)

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"


def single_source_candidates(train, queries, subset, split_key, cand, dev, source,
                             pool_key="train"):
    tr = train[train.subset == subset].reset_index(drop=True)
    trq = tr["input"].astype(str).tolist()
    qq = queries["input"].astype(str).tolist()
    if source == "e5":
        M = (cached_emb("intfloat/multilingual-e5-large", f"{split_key}_q_{subset}", qq, "query: ", dev)
             @ cached_emb("intfloat/multilingual-e5-large", f"{pool_key}_p_{subset}", trq, "passage: ", dev).T)
    elif source == "bge":
        M = (cached_emb("BAAI/bge-m3", f"{split_key}_q_{subset}", qq, "", dev)
             @ cached_emb("BAAI/bge-m3", f"{pool_key}_p_{subset}", trq, "", dev).T)
    else:
        return fused_candidates(train, queries, subset, split_key, cand, dev,
                                pool_key=pool_key)
    C = min(cand, M.shape[1])
    topc = np.argpartition(-M, kth=C - 1, axis=1)[:, :C]
    order = np.argsort(-np.take_along_axis(M, topc, axis=1), axis=1)
    topc = np.take_along_axis(topc, order, axis=1)
    return tr, topc, np.take_along_axis(M, topc, axis=1)


def mbr_utility(tr_ans, topc, fscore):
    nq, C = topc.shape
    w = np.exp(fscore - fscore.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)
    U = np.zeros((nq, C), dtype=np.float32)
    for i in range(nq):
        cs, ns = [], []
        for j in topc[i]:
            c = toks(tr_ans[j])
            cs.append(c)
            ns.append(sum(c.values()))
        for a in range(C):
            u = 0.0
            for b in range(C):
                if a == b:
                    continue
                u += w[i, b] * unigram_f1(cs[a], ns[a], cs[b], ns[b])
            U[i, a] = u
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", required=True)
    ap.add_argument("--sources", nargs="+", default=None,
                    help="parallel to subsets: e5|bge|fused (default fused)")
    ap.add_argument("--cand", type=int, default=20)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sources = args.sources or ["fused"] * len(args.subsets)

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")

    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    results = []
    for s, src in zip(args.subsets, sources):
        vq = val[val.subset == s].reset_index(drop=True)
        tr, topc, fscore = single_source_candidates(train, vq, s, "val", args.cand, dev, src)
        tr_ans = tr["output"].astype(str).to_numpy()
        trq = tr["input"].astype(str).to_numpy()
        gold = vq["output"].astype(str).tolist()
        vqq = vq["input"].astype(str).tolist()
        nq, C = topc.shape

        t0 = time.time()
        pairs = [(vqq[i], str(trq[j])) for i in range(nq) for j in topc[i]]
        X = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        # answer-side rerank: (query, candidate ANSWER) relevance
        apairs = [(vqq[i], str(tr_ans[j])[:1500]) for i in range(nq) for j in topc[i]]
        A = np.asarray(ce.predict(apairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        U = mbr_utility(tr_ans, topc, fscore)
        Rn, Xn, Un, An = norm_rows(fscore), norm_rows(X), norm_rows(U), norm_rows(A)
        np.savez(OUT / "emb_cache" / f"blend_scores_val_{s}.npz",
                 topc=topc, R=Rn, X=Xn, U=Un, A=An)

        # per-row ROUGE proxy for every candidate (needed for exact grid eval)
        # score all nq*C candidate answers once
        flat_refs = [gold[i] for i in range(nq) for _ in range(C)]
        flat_preds = [str(tr_ans[topc[i, a]]) for i in range(nq) for a in range(C)]
        r1, rl = score_pairs(flat_refs, flat_preds)
        P = (0.5 * (r1 + rl)).reshape(nq, C)

        best = None
        singles = {}
        combos = [(a / 10, b / 10, c / 10, (10 - a - b - c) / 10)
                  for a in range(0, 11)
                  for b in range(0, 11 - a)
                  for c in range(0, 11 - a - b)]
        for wr, wx, wu, wa in combos:
            S = wr * Rn + wx * Xn + wu * Un + wa * An
            picked = P[np.arange(nq), S.argmax(axis=1)].mean()
            key = (round(wr, 1), round(wx, 1), round(wu, 1), round(wa, 1))
            if 1.0 in key:
                singles[key] = picked
            if best is None or picked > best[1]:
                best = (key, picked)
        oracle = P.max(axis=1).mean()
        results.append({"subset": s, "src": src, "n": nq,
                        "retr_only": singles[(1.0, 0.0, 0.0, 0.0)],
                        "rerank_only": singles[(0.0, 1.0, 0.0, 0.0)],
                        "mbr_only": singles[(0.0, 0.0, 1.0, 0.0)],
                        "ansrank_only": singles[(0.0, 0.0, 0.0, 1.0)],
                        "best_w": best[0], "best": best[1], "oracle@C": oracle})
        print(f"{s:8s} src={src:5s} retr={singles[(1.0,0.0,0.0,0.0)]:.4f} "
              f"rerank={singles[(0.0,1.0,0.0,0.0)]:.4f} mbr={singles[(0.0,0.0,1.0,0.0)]:.4f} "
              f"ansrank={singles[(0.0,0.0,0.0,1.0)]:.4f} "
              f"BEST{best[0]}={best[1]:.4f} oracle={oracle:.4f} ({time.time()-t0:.0f}s)",
              flush=True)

    df = pd.DataFrame(results)
    df.to_csv(OUT / "exp_blend_select.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
