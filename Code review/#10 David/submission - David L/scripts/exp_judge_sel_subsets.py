"""Phase B3: judge-column headroom on the SELECTION subsets (62% of test rows).

For each selection subset: top-5 candidates by v4 blend score (from cached
val npz matrices), judged with gold by the local 7B judge, vs the judge score
of the currently deployed pick (val_best_current.csv).

Usage:
  MKL_THREADING_LAYER=GNU python exp_judge_sel_subsets.py --n-per-subset 150
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from judge_proxy import PROMPT
from exp_mbr_select import norm_rows

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
SUBSETS = ["Eng_Uga", "Eng_Ken", "Swa_Ken", "Lug_Uga", "Amh_Eth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--n-per-subset", type=int, default=150)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    cur = pd.read_csv(OUT / "val_best_current.csv").set_index("ID")
    cfg = json.loads((Path(__file__).parent / "blend_config_v4.json").read_text())

    rng = np.random.RandomState(args.seed)
    tasks = []  # (ID, subset, kind, text)
    for s in SUBSETS:
        d = np.load(OUT / "emb_cache" / f"blend_scores_val_{s}.npz")
        topc = d["topc"]
        wr, wx, wu, wa = cfg[s]["w"]
        S = np.zeros_like(d["R"])
        for w, key in ((wr, "R"), (wx, "X"), (wu, "U"), (wa, "A")):
            if w:
                S += w * norm_rows(d[key])
        tr_ans = train[train.subset == s].reset_index(drop=True)["output"].astype(str).to_numpy()
        sub = val[val.subset == s].reset_index(drop=True)
        assert len(sub) == topc.shape[0], (s, len(sub), topc.shape)
        rows = rng.choice(len(sub), min(args.n_per_subset, len(sub)), replace=False)
        for i in rows:
            sid = sub.iloc[i]["ID"]
            order = np.argsort(-S[i])[: args.topk]
            for rank, c in enumerate(order):
                tasks.append((sid, s, f"cand{rank}", str(tr_ans[topc[i][c]])))
            tasks.append((sid, s, "deployed", str(cur.loc[sid, "pred"])))
    df = pd.DataFrame(tasks, columns=["ID", "subset", "kind", "text"])
    print(f"{len(df)} judge calls")

    vmeta = val.set_index("ID")[["input", "output"]]
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    prompts = []
    for _, r in df.iterrows():
        m = vmeta.loc[r.ID]
        msg = [{"role": "user", "content": PROMPT.format(
            q=str(m["input"])[:2000], ref=str(m["output"])[:3000],
            cand=r.text[:3000])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp)
    df["judge_norm"] = [((int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1) - 1) / 4.0
                        for o in outs]
    df.to_csv(OUT / "judge_samples_b3_sel.csv", index=False)

    rep = []
    for (sid, s), grp in df.groupby(["ID", "subset"], sort=False):
        cands = grp[grp.kind != "deployed"]
        rep.append({"subset": s,
                    "deployed": grp[grp.kind == "deployed"].judge_norm.iloc[0],
                    "top1_blend": cands[cands.kind == "cand0"].judge_norm.iloc[0],
                    "oracle5": cands.judge_norm.max()})
    r = pd.DataFrame(rep).groupby("subset").mean().round(4)
    r["headroom"] = (r.oracle5 - r.deployed).round(4)
    print(r.to_string())


if __name__ == "__main__":
    main()
