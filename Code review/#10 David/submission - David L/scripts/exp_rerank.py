"""Ensemble retrieve -> cross-encoder rerank, for the high-dup subsets.

Pipeline per subset:
  1. Compute candidate train rows via ensemble of normalized sims
     (e5 + bge + tfidf char-wb).  Take top-C candidates by ensemble score.
  2. Re-rank the C candidates with bge-reranker-v2-m3 on
     (val_question, train_question) pairs.
  3. Predict the answer of the rank-1 train question.

Reports: ensemble-top1 vs reranked-top1 (proxy = (R1+RL)/2), plus hit@1.
"""
from __future__ import annotations
import argparse, time
import numpy as np, pandas as pd, torch
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
HIGH_DUP = ["Eng_Uga", "Eng_Ken", "Lug_Uga", "Swa_Ken", "Eng_Eth"]


def emb(model, texts, prefix, bs=128):
    if prefix: texts = [prefix + t for t in texts]
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def norm_rows(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=HIGH_DUP)
    ap.add_argument("--cand", type=int, default=10, help="candidates to rerank")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train = pd.read_csv(DATA / "Train.csv"); val = pd.read_csv(DATA / "Val.csv")

    print("Loading embedders ...", flush=True)
    e5 = SentenceTransformer("intfloat/multilingual-e5-large", device=dev)
    bge = SentenceTransformer("BAAI/bge-m3", device=dev)

    # precompute ensemble candidate indices per subset (keep on CPU)
    cand = {}
    for s in args.subsets:
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        trq = tr["input"].astype(str).tolist(); vqq = vq["input"].astype(str).tolist()
        s_e5 = emb(e5, vqq, "query: ") @ emb(e5, trq, "passage: ").T
        s_bge = emb(bge, vqq, "") @ emb(bge, trq, "").T
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True, min_df=1)
        Xt = vec.fit_transform(trq); s_tf = linear_kernel(vec.transform(vqq), Xt)
        M = norm_rows(s_e5) + norm_rows(s_bge) + norm_rows(s_tf)
        C = min(args.cand, M.shape[1])
        topc = np.argpartition(-M, kth=C-1, axis=1)[:, :C]
        order = np.argsort(-np.take_along_axis(M, topc, axis=1), axis=1)
        topc = np.take_along_axis(topc, order, axis=1)  # nq x C, ensemble-sorted
        cand[s] = (tr, vq, trq, topc)
        print(f"  candidates ready: {s}", flush=True)
    del e5, bge; torch.cuda.empty_cache()

    print("Loading reranker ...", flush=True)
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    rows = []
    for s in args.subsets:
        tr, vq, trq, topc = cand[s]
        tr_ans = tr["output"].astype(str).to_numpy()
        gold = vq["output"].astype(str).to_numpy()
        vqq = vq["input"].astype(str).tolist()
        # build pairs (val_q, cand_train_q)
        pairs, owner = [], []
        for i in range(len(vqq)):
            for j in topc[i]:
                pairs.append((vqq[i], trq[j])); owner.append(i)
        t0 = time.time()
        scores = ce.predict(pairs, batch_size=256, show_progress_bar=False)
        scores = np.asarray(scores)
        # pick best candidate per query
        rr_pred = np.empty(len(vqq), dtype=object)
        ens_pred = tr_ans[topc[:, 0]]
        ptr = 0
        per_q = topc.shape[1]
        sc = scores.reshape(len(vqq), per_q)
        best = sc.argmax(axis=1)
        for i in range(len(vqq)):
            rr_pred[i] = tr_ans[topc[i, best[i]]]
        # score
        er1, erl = score_pairs(gold.tolist(), ens_pred.tolist())
        rr1, rrl = score_pairs(gold.tolist(), rr_pred.tolist())
        ehit = np.mean([ens_pred[i] == gold[i] for i in range(len(gold))])
        rhit = np.mean([rr_pred[i] == gold[i] for i in range(len(gold))])
        rows.append((s, len(vq), 0.5*(er1.mean()+erl.mean()), ehit,
                     0.5*(rr1.mean()+rrl.mean()), rhit))
        print(f"  {s:8s} n={len(vq):4d}  ENS proxy={rows[-1][2]:.3f} hit@1={ehit:.3f}  "
              f"RERANK proxy={rows[-1][4]:.3f} hit@1={rhit:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    print("\n==== SUMMARY (ensemble-top1 vs reranked) ====")
    for s, n, ep, eh, rp, rh in rows:
        print(f"{s:8s} ens={ep:.3f} -> rerank={rp:.3f}  (delta {rp-ep:+.3f})")


if __name__ == "__main__":
    main()
