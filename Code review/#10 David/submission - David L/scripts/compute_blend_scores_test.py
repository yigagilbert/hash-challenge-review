"""Compute and save the 4 blend score matrices (R/X/U/A) + topc for TEST
queries, per subset — same construction as exp_blend_select.py on val.
Saved to emb_cache/blend_scores_test_<subset>.npz for the trained ranker.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp_blend_select import single_source_candidates, mbr_utility
from exp_mbr_select import norm_rows

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"

CFG = json.loads((DATA / "solution" / "scripts" / "blend_config_v4.json").read_text())


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(DATA / "Train.csv")
    test = pd.read_csv(DATA / "Test.csv")
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    for s, cfg in CFG.items():
        f = OUT / "emb_cache" / f"blend_scores_test_{s}.npz"
        if f.exists():
            print(f"{s}: exists, skip")
            continue
        tq = test[test.subset == s].reset_index(drop=True)
        t0 = time.time()
        tr, topc, fscore = single_source_candidates(train, tq, s, "test", 20, dev, cfg["source"])
        tr_ans = tr["output"].astype(str).to_numpy()
        trq = tr["input"].astype(str).to_numpy()
        qq = tq["input"].astype(str).tolist()
        nq, C = topc.shape
        pairs = [(qq[i], str(trq[j])) for i in range(nq) for j in topc[i]]
        X = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        apairs = [(qq[i], str(tr_ans[j])[:1500]) for i in range(nq) for j in topc[i]]
        A = np.asarray(ce.predict(apairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        U = mbr_utility(tr_ans, topc, fscore)
        np.savez(f, topc=topc, R=norm_rows(fscore), X=norm_rows(X),
                 U=norm_rows(U), A=norm_rows(A), Rraw=fscore, Xraw=X, Araw=A)
        print(f"{s}: n={nq} saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
