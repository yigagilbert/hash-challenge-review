"""Dump C=40 blend score matrices for Lug_Uga (val + test) for the ranker retry."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp_blend_select import single_source_candidates, mbr_utility
from exp_mbr_select import norm_rows

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
S = "Lug_Uga"
C = 40


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(DATA / "Train.csv")
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    for split_key, df in (("val", pd.read_csv(DATA / "Val.csv")),
                          ("test", pd.read_csv(DATA / "Test.csv"))):
        q = df[df.subset == S].reset_index(drop=True)
        t0 = time.time()
        tr, topc, fscore = single_source_candidates(train, q, S, split_key, C, dev, "fused")
        tr_ans = tr["output"].astype(str).to_numpy()
        trq = tr["input"].astype(str).to_numpy()
        qq = q["input"].astype(str).tolist()
        nq, Cc = topc.shape
        pairs = [(qq[i], str(trq[j])) for i in range(nq) for j in topc[i]]
        X = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, Cc)
        apairs = [(qq[i], str(tr_ans[j])[:1500]) for i in range(nq) for j in topc[i]]
        A = np.asarray(ce.predict(apairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, Cc)
        U = mbr_utility(tr_ans, topc, fscore)
        np.savez(OUT / "emb_cache" / f"blend_scores_{split_key}40_{S}.npz",
                 topc=topc, R=norm_rows(fscore), X=norm_rows(X),
                 U=norm_rows(U), A=norm_rows(A))
        print(f"{split_key}: n={nq} C={Cc} saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
