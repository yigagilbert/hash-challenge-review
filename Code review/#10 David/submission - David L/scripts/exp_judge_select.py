"""Phase B1: with-gold judge scores over the saved val MBR-16 samples.

Sizes the judge-column headroom: judge(oracle pick) vs judge(consensus pick)
per gen subset. Judge = local Qwen2.5-7B, judge_proxy.PROMPT rubric.

Usage:
  MKL_THREADING_LAYER=GNU python exp_judge_select.py --n-per-subset 200
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from judge_proxy import PROMPT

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
    ap.add_argument("--samples", default="mbr_samples_14b_val_n16.csv")
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--n-per-subset", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="b1_gold")
    args = ap.parse_args()

    samples = pd.read_csv(OUT / args.samples)
    val = pd.read_csv(DATA / "Val.csv")
    meta = val.set_index("ID")[["input", "output"]]

    rng = np.random.RandomState(args.seed)
    keep = []
    for s, g in samples.groupby("subset"):
        ids = g.ID.unique()
        if len(ids) > args.n_per_subset:
            ids = rng.choice(ids, args.n_per_subset, replace=False)
        keep.append(samples[samples.ID.isin(ids)])
    df = pd.concat(keep).reset_index(drop=True)
    print(f"judging {len(df)} samples for {df.ID.nunique()} questions")

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    prompts = []
    for _, r in df.iterrows():
        m = meta.loc[r.ID]
        msg = [{"role": "user", "content": PROMPT.format(
            q=str(m["input"])[:2000], ref=str(m["output"])[:3000],
            cand=str(r["text"])[:3000])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp)
    df["judge"] = [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
                   for o in outs]
    df["judge_norm"] = (df.judge - 1) / 4.0
    df.to_csv(OUT / f"judge_samples_{args.tag}.csv", index=False)

    rows = []
    for (sid, subset), grp in df.groupby(["ID", "subset"], sort=False):
        cnts = [Counter(WORD_RE.findall(str(t).lower())) for t in grp.text]
        k = len(cnts)
        cons = np.array([np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i])
                         for i in range(k)])
        jn = grp.judge_norm.to_numpy()
        rows.append({"subset": subset, "pick": jn[cons.argmax()],
                     "oracle": jn.max(), "mean": jn.mean(),
                     "frac5": (grp.judge.to_numpy() == 5).mean()})
    rep = pd.DataFrame(rows).groupby("subset").mean().round(4)
    print(rep.to_string())


if __name__ == "__main__":
    main()
