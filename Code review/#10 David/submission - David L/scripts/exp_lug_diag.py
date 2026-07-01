"""Why does Lug_Uga retrieval stall at ~0.52 when the oracle is 0.87?

Diagnostics on Lug_Uga val:
  - top-1 exact-hit rate (retrieved answer == gold) for each retriever.
  - recall@k: is the gold answer present among the top-k retrieved answers?
    If recall@k is high but top-1 low, a re-ranker / better scoring fixes it.
  - retriever ensembles: e5 + bge + tfidf (sum of normalized sims).
"""
from __future__ import annotations
import numpy as np, pandas as pd, torch, re
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
S = "Lug_Uga"
K = 20

train = pd.read_csv(DATA / "Train.csv"); val = pd.read_csv(DATA / "Val.csv")
tr = train[train.subset == S].reset_index(drop=True)
vq = val[val.subset == S].reset_index(drop=True)
tr_ans = tr["output"].astype(str).to_numpy()
tr_q = tr["input"].astype(str).tolist()
vq_q = vq["input"].astype(str).tolist()
gold = vq["output"].astype(str).to_numpy()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def emb(repo, texts, prefix=""):
    m = SentenceTransformer(repo, device=dev)
    if prefix: texts = [prefix + t for t in texts]
    e = m.encode(texts, batch_size=128, normalize_embeddings=True,
                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    del m; torch.cuda.empty_cache(); return e

# dense sims
sims = {}
te = emb("intfloat/multilingual-e5-large", tr_q, "passage: ")
qe = emb("intfloat/multilingual-e5-large", vq_q, "query: ")
sims["e5"] = qe @ te.T
te = emb("BAAI/bge-m3", tr_q); qe = emb("BAAI/bge-m3", vq_q)
sims["bge"] = qe @ te.T
# tfidf
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True, min_df=1)
Xt = vec.fit_transform(tr_q); Xq = vec.transform(vq_q)
sims["tfidf"] = linear_kernel(Xq, Xt)
# word-level tfidf too
vec2 = TfidfVectorizer(analyzer="word", ngram_range=(1,2), sublinear_tf=True, min_df=1)
Xt2 = vec2.fit_transform(tr_q); Xq2 = vec2.transform(vq_q)
sims["tfidfw"] = linear_kernel(Xq2, Xt2)

# gold exact-duplicate row indices in train (for recall@k)
ans_to_idxs = defaultdict(list)
for i, a in enumerate(tr_ans):
    ans_to_idxs[a].append(i)
gold_in_train = np.array([g in ans_to_idxs for g in gold])
print(f"Lug_Uga val n={len(vq)}  gold-has-exact-train-dup: {gold_in_train.mean():.3f}")

def eval_sim(name, M):
    order = np.argsort(-M, axis=1)
    top1 = tr_ans[order[:, 0]]
    r1, rl = score_pairs(gold.tolist(), top1.tolist())
    # exact hit @1
    hit1 = np.mean([top1[i] == gold[i] for i in range(len(gold))])
    # recall@k (gold answer string among top-k retrieved answers)
    recK = np.mean([gold[i] in set(tr_ans[order[i, :K]]) for i in range(len(gold))])
    rec5 = np.mean([gold[i] in set(tr_ans[order[i, :5]]) for i in range(len(gold))])
    print(f"{name:14s} proxy={0.5*(r1.mean()+rl.mean()):.3f}  hit@1={hit1:.3f}  "
          f"recall@5={rec5:.3f}  recall@{K}={recK:.3f}")
    return order

for n in ["e5", "bge", "tfidf", "tfidfw"]:
    eval_sim(n, sims[n])

# ensembles (normalize each sim row to z-ish by rank-free min-max then sum)
def norm(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)
for combo in [["e5","tfidf"], ["e5","bge"], ["e5","bge","tfidf"], ["e5","tfidfw"], ["e5","bge","tfidf","tfidfw"]]:
    M = sum(norm(sims[c]) for c in combo)
    eval_sim("+".join(combo), M)
