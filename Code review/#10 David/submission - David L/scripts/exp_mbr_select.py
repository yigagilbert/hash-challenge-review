"""MBR / consensus answer selection over fused retrieval candidates.

Per subset:
  1. Fused candidate scores (e5 + bge-m3 + tfidf char_wb, row-normalised sum)
     -> top-C candidate train rows per val query.  Embeddings cached on disk.
  2. Selection strategies compared on val:
       top1   : fused rank-1 answer (baseline)
       mbr    : answer maximising score-weighted mean unigram-F1 vs the other
                candidate ANSWERS (consensus pick; exploits duplicate clusters)
       blend  : lambda * fused_norm + (1-lambda) * mbr_utility_norm
  3. Report proxy (R1+RL)/2 per subset / strategy.

Usage:
  python exp_mbr_select.py --subsets Lug_Uga Eng_Uga --cand 20 --lambdas 0 0.3 0.5
"""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
EMB_CACHE = OUT / "emb_cache"
EMB_CACHE.mkdir(exist_ok=True)

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def toks(text: str) -> Counter:
    return Counter(_WORD_RE.findall(str(text).lower()))


def unigram_f1(c1: Counter, n1: int, c2: Counter, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 0.0
    inter = sum((c1 & c2).values())
    if inter == 0:
        return 0.0
    p = inter / n2
    r = inter / n1
    return 2 * p * r / (p + r)


def cached_emb(model_name: str, key: str, texts: list[str], prefix: str, dev: str):
    f = EMB_CACHE / f"{model_name.split('/')[-1]}_{key}.npy"
    if f.exists():
        return np.load(f)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=dev)
    e = model.encode([prefix + t for t in texts] if prefix else texts,
                     batch_size=128, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    np.save(f, e)
    del model
    torch.cuda.empty_cache()
    return e


def norm_rows(M):
    mn = M.min(axis=1, keepdims=True)
    mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def fused_candidates(train, queries, subset, split_key, cand, dev, pool_key="train"):
    tr = train[train.subset == subset].reset_index(drop=True)
    trq = tr["input"].astype(str).tolist()
    qq = queries["input"].astype(str).tolist()
    s_e5 = (cached_emb("intfloat/multilingual-e5-large", f"{split_key}_q_{subset}", qq, "query: ", dev)
            @ cached_emb("intfloat/multilingual-e5-large", f"{pool_key}_p_{subset}", trq, "passage: ", dev).T)
    s_bge = (cached_emb("BAAI/bge-m3", f"{split_key}_q_{subset}", qq, "", dev)
             @ cached_emb("BAAI/bge-m3", f"{pool_key}_p_{subset}", trq, "", dev).T)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    Xt = vec.fit_transform(trq)
    s_tf = linear_kernel(vec.transform(qq), Xt)
    M = norm_rows(s_e5) + norm_rows(s_bge) + norm_rows(s_tf)
    C = min(cand, M.shape[1])
    topc = np.argpartition(-M, kth=C - 1, axis=1)[:, :C]
    order = np.argsort(-np.take_along_axis(M, topc, axis=1), axis=1)
    topc = np.take_along_axis(topc, order, axis=1)
    fscore = np.take_along_axis(M, topc, axis=1)
    return tr, topc, fscore


def mbr_pick(answers: list[str], weights: np.ndarray, lam: float, fused_norm: np.ndarray):
    """Return index of selected answer."""
    C = len(answers)
    cs = [toks(a) for a in answers]
    ns = [sum(c.values()) for c in cs]
    util = np.zeros(C)
    for i in range(C):
        u = 0.0
        for j in range(C):
            if i == j:
                continue
            u += weights[j] * unigram_f1(cs[i], ns[i], cs[j], ns[j])
        util[i] = u
    rng = util.max() - util.min()
    util_n = (util - util.min()) / (rng + 1e-9)
    final = lam * fused_norm + (1 - lam) * util_n
    return int(final.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+",
                    default=["Aka_Gha", "Amh_Eth", "Eng_Eth", "Eng_Gha",
                             "Eng_Ken", "Eng_Uga", "Lug_Uga", "Swa_Ken"])
    ap.add_argument("--cand", type=int, default=20)
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.3, 0.5])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")

    summary = []
    for s in args.subsets:
        vq = val[val.subset == s].reset_index(drop=True)
        tr, topc, fscore = fused_candidates(train, vq, s, "val", args.cand, dev)
        tr_ans = tr["output"].astype(str).to_numpy()
        gold = vq["output"].astype(str).tolist()
        nq, C = topc.shape

        t0 = time.time()
        # weights: softmax over fused score (temperature 1 on the 0..3 scale)
        w = np.exp(fscore - fscore.max(axis=1, keepdims=True))
        w = w / w.sum(axis=1, keepdims=True)
        fused_n = norm_rows(fscore)

        preds = {f"mbr_l{lam:g}": [] for lam in args.lambdas}
        for i in range(nq):
            answers = [tr_ans[j] for j in topc[i]]
            for lam in args.lambdas:
                k = mbr_pick(answers, w[i], lam, fused_n[i])
                preds[f"mbr_l{lam:g}"].append(answers[k])

        res = {"subset": s, "n": nq}
        r1, rl = score_pairs(gold, tr_ans[topc[:, 0]].tolist())
        res["top1"] = 0.5 * (r1.mean() + rl.mean())
        for name, p in preds.items():
            r1, rl = score_pairs(gold, p)
            res[name] = 0.5 * (r1.mean() + rl.mean())
        summary.append(res)
        extras = "  ".join(f"{k}={v:.4f}" for k, v in res.items() if k not in ("subset", "n"))
        print(f"{s:8s} n={nq:4d}  {extras}  ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(summary)
    df.to_csv(OUT / "exp_mbr_select.csv", index=False)
    print("\n", df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
