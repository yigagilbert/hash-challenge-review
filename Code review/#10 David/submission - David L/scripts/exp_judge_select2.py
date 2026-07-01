"""Phase B2: reference-free judge selection (deployable at test time).

Rates each of the 16 MBR samples against the TOP-1 RETRIEVED train answer
(pseudo-reference, available at test time), picks argmax rating with
consensus tie-break, then evaluates the pick using the WITH-GOLD judge
scores from phase B1 (judge_samples_b1_gold.csv) on the same questions.

Usage:
  MKL_THREADING_LAYER=GNU python exp_judge_select2.py
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from judge_proxy import PROMPT
from exp_rag_strongmodel import TFIDF_SUBSETS, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    if not inter:
        return 0.0
    p, r = inter / n2, inter / n1
    return 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--tag", default="b2_pseudo")
    args = ap.parse_args()

    b1 = pd.read_csv(OUT / "judge_samples_b1_gold.csv")  # ID,subset,sample_idx,text,judge,judge_norm,...
    val = pd.read_csv(DATA / "Val.csv").set_index("ID")
    train = pd.read_csv(DATA / "Train.csv")
    ids = b1.ID.unique()
    print(f"{len(ids)} questions, {len(b1)} samples")

    # top-1 retrieved train answer per question (same retrieval family as RAG)
    dev = "cuda"
    subsets = b1.subset.unique().tolist()
    need_dense = any(s not in TFIDF_SUBSETS for s in subsets)
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=dev) if need_dense else None
    pseudo = {}
    for s in subsets:
        tr = train[train.subset == s].reset_index(drop=True)
        sids = [i for i in ids if val.loc[i, "subset"] == s]
        qs = [str(val.loc[i, "input"]) for i in sids]
        idx = topk_indices(tr["input"].astype(str).tolist(), qs, 1, encoder, s in TFIDF_SUBSETS)
        for i, sid in enumerate(sids):
            pseudo[sid] = str(tr.iloc[idx[i][0]]["output"])
    if encoder is not None:
        del encoder
        torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    prompts = []
    for _, r in b1.iterrows():
        msg = [{"role": "user", "content": PROMPT.format(
            q=str(val.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
            cand=str(r["text"])[:3000])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp)
    b1["judge_pseudo"] = [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
                          for o in outs]
    b1.to_csv(OUT / f"judge_samples_{args.tag}.csv", index=False)

    rows = []
    for (sid, subset), grp in b1.groupby(["ID", "subset"], sort=False):
        cnts = [Counter(WORD_RE.findall(str(t).lower())) for t in grp.text]
        k = len(cnts)
        cons = np.array([np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i])
                         for i in range(k)])
        jp = grp.judge_pseudo.to_numpy().astype(float)
        jn = grp.judge_norm.to_numpy()  # with-gold eval scores
        pick = np.argmax(jp + 0.01 * cons)        # pseudo-judge, consensus tie-break
        rows.append({"subset": subset,
                     "cons_pick": jn[cons.argmax()],
                     "pseudo_pick": jn[pick],
                     "oracle": jn.max()})
    rep = pd.DataFrame(rows).groupby("subset").mean().round(4)
    print(rep.to_string())


if __name__ == "__main__":
    main()
