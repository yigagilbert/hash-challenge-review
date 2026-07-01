"""Offline LLM-as-judge proxy for the Zindi composite metric.

Rates predicted answers 1-5 against the gold reference with a local
Qwen2.5-7B-Instruct (greedy, single integer output), then reports
    judge_norm = (rating - 1) / 4
    composite ~= 0.37*R1 + 0.37*RL + 0.26*judge_norm

We don't know the real judge's prompt/model, so this is a RELATIVE proxy:
good for comparing two candidate systems, not for predicting the absolute
leaderboard number.

Usage:
  python judge_proxy.py --pred-csv ../outputs/val_pred_v3_ensemble.csv \
      --pred-col pred --n-per-subset 100 --tag v3_ensemble
The pred CSV must have columns: ID, subset, pred (or --pred-col), and the
val gold is joined from Val.csv by ID.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"

PROMPT = """You are evaluating the quality of an answer to a health question. Compare the CANDIDATE answer to the REFERENCE answer (the gold standard written by a health expert).

QUESTION:
{q}

REFERENCE ANSWER:
{ref}

CANDIDATE ANSWER:
{cand}

Rate the CANDIDATE on a scale of 1 to 5:
1 = wrong language, empty, or completely irrelevant/incorrect
2 = mostly irrelevant or substantially incorrect
3 = partially correct but missing key information from the reference
4 = correct and covers most key information, minor omissions or additions
5 = fully correct, complete, same language and similar level of detail as the reference

Respond with ONLY the single digit rating (1, 2, 3, 4, or 5)."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", required=True)
    ap.add_argument("--pred-col", default="pred")
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--n-per-subset", type=int, default=100, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    val = pd.read_csv(DATA / "Val.csv")
    pred = pd.read_csv(args.pred_csv)
    df = val.merge(pred[["ID", args.pred_col]], on="ID", how="inner")
    df = df.rename(columns={args.pred_col: "pred"})
    assert len(df), "no rows after join"

    rng = np.random.RandomState(args.seed)
    if args.n_per_subset:
        parts = []
        for s, g in df.groupby("subset"):
            if len(g) > args.n_per_subset:
                g = g.iloc[rng.choice(len(g), args.n_per_subset, replace=False)]
            parts.append(g)
        df = pd.concat(parts).reset_index(drop=True)
    print(f"Judging {len(df)} rows from {args.pred_csv}")

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    prompts = []
    for _, r in df.iterrows():
        msg = [{"role": "user", "content": PROMPT.format(
            q=str(r["input"])[:2000], ref=str(r["output"])[:3000],
            cand=str(r["pred"])[:3000])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp)

    ratings = []
    for o in outs:
        m = re.search(r"[1-5]", o.outputs[0].text)
        ratings.append(int(m.group()) if m else 1)
    df["judge"] = ratings
    df["judge_norm"] = (df["judge"] - 1) / 4.0

    r1, rl = score_pairs(df["output"].astype(str).tolist(), df["pred"].astype(str).tolist())
    df["r1"], df["rl"] = r1, rl
    df["composite"] = 0.37 * df.r1 + 0.37 * df.rl + 0.26 * df.judge_norm

    print(f"\n=== {args.tag} (n={len(df)}) ===")
    print(f"R1={df.r1.mean():.4f}  RL={df.rl.mean():.4f}  "
          f"judge={df.judge_norm.mean():.4f}  COMPOSITE={df.composite.mean():.4f}")
    per = df.groupby("subset").agg(n=("ID", "size"), r1=("r1", "mean"),
                                   rl=("rl", "mean"), judge=("judge_norm", "mean"),
                                   composite=("composite", "mean")).round(4)
    print(per.to_string())
    df[["ID", "subset", "judge", "judge_norm", "r1", "rl", "composite"]].to_csv(
        OUT / f"judge_{args.tag}.csv", index=False)
    print(f"Saved -> {OUT / f'judge_{args.tag}.csv'}")


if __name__ == "__main__":
    main()
