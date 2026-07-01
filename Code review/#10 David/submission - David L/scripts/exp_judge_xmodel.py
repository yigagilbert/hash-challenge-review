"""Phase B2b: cross-model check — evaluate consensus picks vs pseudo-judge
picks with an INDEPENDENT judge (Qwen3-14B, not used in selection).

Reads judge_samples_b2_pseudo.csv (has per-sample with-gold 7B ratings and
pseudo-ref 7B ratings), recomputes both picks, then rates only the two picked
answers per question with Qwen3-14B against gold.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from judge_proxy import PROMPT

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
JUDGE = "Qwen/Qwen3-14B"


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
    df = pd.read_csv(OUT / "judge_samples_b2_pseudo.csv")
    val = pd.read_csv(DATA / "Val.csv").set_index("ID")

    picks = []
    for (sid, subset), grp in df.groupby(["ID", "subset"], sort=False):
        cnts = [Counter(WORD_RE.findall(str(t).lower())) for t in grp.text]
        k = len(cnts)
        cons = np.array([np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i])
                         for i in range(k)])
        jp = grp.judge_pseudo.to_numpy().astype(float)
        texts = grp.text.tolist()
        picks.append({"ID": sid, "subset": subset,
                      "cons_text": texts[int(cons.argmax())],
                      "pseudo_text": texts[int(np.argmax(jp + 0.01 * cons))]})
    pk = pd.DataFrame(picks)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE)
    llm = LLM(model=JUDGE, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, quantization="bitsandbytes",
              load_format="bitsandbytes")
    sp = SamplingParams(temperature=0.0, max_tokens=8)

    prompts = []
    for col in ["cons_text", "pseudo_text"]:
        for _, r in pk.iterrows():
            msg = [{"role": "user", "content": PROMPT.format(
                q=str(val.loc[r.ID, "input"])[:2000],
                ref=str(val.loc[r.ID, "output"])[:3000],
                cand=str(r[col])[:3000])}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False))
    outs = llm.generate(prompts, sp)
    ratings = [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
               for o in outs]
    n = len(pk)
    pk["xj_cons"] = [(r - 1) / 4.0 for r in ratings[:n]]
    pk["xj_pseudo"] = [(r - 1) / 4.0 for r in ratings[n:]]
    pk.to_csv(OUT / "judge_xmodel_picks.csv", index=False)
    rep = pk.groupby("subset")[["xj_cons", "xj_pseudo"]].mean().round(4)
    rep["delta"] = (rep.xj_pseudo - rep.xj_cons).round(4)
    print(rep.to_string())


if __name__ == "__main__":
    main()
