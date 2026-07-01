"""Phase B4: reference-free relevance selection on the selection subsets.

Rates each top-5 blend candidate AND the deployed pick with a reference-free
relevance rubric (7B). Swaps TargetLLM to the best alternative only when it
out-rates the deployed pick by >= --margin. Evaluates swaps two ways:
  1. with-gold 7B judge scores from phase B3 (judge_samples_b3_sel.csv)
  2. independent Qwen3-14B with-gold judge on (deployed, swapped) pairs

Usage:
  HF_HUB_CACHE=/mnt/docker/hf_cache MKL_THREADING_LAYER=GNU \
      python exp_judge_relfree.py --margin 1
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from judge_proxy import PROMPT

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"

RELFREE_PROMPT = """You are evaluating whether an answer directly addresses a health question.

QUESTION:
{q}

ANSWER:
{cand}

Rate the ANSWER on a scale of 1 to 5:
1 = wrong language for the question, empty, or completely off-topic
2 = mostly off-topic: answers a different question than the one asked
3 = related topic but does not answer the specific question asked
4 = answers the question with minor gaps or extra unrelated content
5 = directly and completely answers the specific question asked, in the same language

Respond with ONLY the single digit rating (1, 2, 3, 4, or 5)."""


def rate(llm, tok, prompts, sp, thinking_kw=None):
    kw = thinking_kw or {}
    rendered = [tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False,
        add_generation_prompt=True, **kw) for p in prompts]
    outs = llm.generate(rendered, sp)
    return [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
            for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=int, default=1)
    args = ap.parse_args()

    b3 = pd.read_csv(OUT / "judge_samples_b3_sel.csv")  # ID,subset,kind,text,judge_norm
    val = pd.read_csv(DATA / "Val.csv").set_index("ID")

    # --- pass 1: reference-free ratings with the 7B judge ---
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    tok7 = AutoTokenizer.from_pretrained("unsloth/qwen2.5-7b-instruct")
    llm = LLM(model="unsloth/qwen2.5-7b-instruct", dtype="bfloat16",
              gpu_memory_utilization=0.80, max_model_len=4096, enforce_eager=True)
    prompts = [RELFREE_PROMPT.format(q=str(val.loc[r.ID, "input"])[:2000],
                                     cand=str(r.text)[:3000])
               for _, r in b3.iterrows()]
    b3["relfree"] = rate(llm, tok7, prompts, sp)
    del llm
    import torch, gc
    gc.collect()
    torch.cuda.empty_cache()

    # --- apply margin rule ---
    picks = []
    for (sid, s), grp in b3.groupby(["ID", "subset"], sort=False):
        dep = grp[grp.kind == "deployed"].iloc[0]
        cands = grp[grp.kind != "deployed"]
        best = cands.loc[cands.relfree.idxmax()]
        swapped = best.relfree >= dep.relfree + args.margin
        chosen = best if swapped else dep
        picks.append({"ID": sid, "subset": s, "swapped": swapped,
                      "dep_text": dep.text, "new_text": chosen.text,
                      "dep_gold7": dep.judge_norm, "new_gold7": chosen.judge_norm})
    pk = pd.DataFrame(picks)
    print(f"swap rate: {pk.swapped.mean():.3f}")

    # --- pass 2: independent Qwen3-14B with-gold eval on swapped rows ---
    sw = pk[pk.swapped].reset_index(drop=True)
    if len(sw):
        tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
        llm = LLM(model="Qwen/Qwen3-14B", dtype="bfloat16", gpu_memory_utilization=0.85,
                  max_model_len=4096, enforce_eager=True, quantization="bitsandbytes",
                  load_format="bitsandbytes")
        for col, dst in (("dep_text", "dep_x14"), ("new_text", "new_x14")):
            prompts = [PROMPT.format(q=str(val.loc[r.ID, "input"])[:2000],
                                     ref=str(val.loc[r.ID, "output"])[:3000],
                                     cand=str(r[col])[:3000])
                       for _, r in sw.iterrows()]
            sw[dst] = [(x - 1) / 4.0 for x in
                       rate(llm, tok3, prompts, sp, {"enable_thinking": False})]
    pk.to_csv(OUT / "judge_relfree_picks.csv", index=False)
    sw.to_csv(OUT / "judge_relfree_swapped.csv", index=False)

    print("\n== with-gold 7B judge (all rows, swap rule applied) ==")
    rep = pk.groupby("subset").agg(n=("ID", "size"), swap=("swapped", "mean"),
                                   dep=("dep_gold7", "mean"), new=("new_gold7", "mean")).round(4)
    rep["delta"] = (rep.new - rep.dep).round(4)
    print(rep.to_string())
    if len(sw):
        print("\n== independent Qwen3-14B judge (swapped rows only) ==")
        r2 = sw.groupby("subset").agg(n=("ID", "size"), dep=("dep_x14", "mean"),
                                      new=("new_x14", "mean")).round(4)
        r2["delta"] = (r2.new - r2.dep).round(4)
        print(r2.to_string())


if __name__ == "__main__":
    main()
