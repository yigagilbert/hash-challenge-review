"""Judge column for v24: re-judge ONLY Eng_Gha/Eng_Eth over their per-subset
5-way pool (4 bases + Aya-Expanse). Aka_Gha keeps v23's judge. 7B pseudo-ref
judge, argmax(rating + 0.01*consensus).
"""
from __future__ import annotations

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
SUB = DATA / "solution" / "submissions"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
ADD_AYA = {"Eng_Gha", "Eng_Eth"}
BASE4 = ["mbr_samples_14b_final_test_n32.csv", "mbr_samples_qwen3_14b_final_test_n16.csv",
         "mbr_samples_gemma_final_test_n16.csv", "mbr_samples_mistral_final_test_n16.csv"]


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    return 0.0 if not inter else 2 * (inter / n2) * (inter / n1) / ((inter / n2) + (inter / n1))


def main():
    base4 = pd.concat([pd.read_csv(OUT / f) for f in BASE4], ignore_index=True)
    base4 = base4[base4.subset.isin(ADD_AYA)]
    aya = pd.read_csv(OUT / "mbr_samples_aya_final_test_n16.csv")
    samples = pd.concat([base4, aya], ignore_index=True)
    samples["text"] = samples["text"].astype(str)

    test = pd.read_csv(DATA / "Test.csv").set_index("ID")
    train = pd.read_csv(DATA / "Train.csv")
    vpool = pd.read_csv(DATA / "Val.csv")
    pool = pd.concat([train, vpool[train.columns]], ignore_index=True)
    subsets = sorted(samples.subset.unique().tolist())
    ids = samples.ID.unique()
    print(f"{len(ids)} questions, {len(samples)} pooled samples (5-way Eng), subsets={subsets}")

    dev = "cuda"
    need_dense = any(s not in TFIDF_SUBSETS for s in subsets)
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=dev) if need_dense else None
    pseudo = {}
    for s in subsets:
        tr = pool[pool.subset == s].reset_index(drop=True)
        sids = [i for i in ids if test.loc[i, "subset"] == s]
        qs = [str(test.loc[i, "input"]) for i in sids]
        idx = topk_indices(tr["input"].astype(str).tolist(), qs, 1, encoder, s in TFIDF_SUBSETS)
        for i, sid in enumerate(sids):
            pseudo[sid] = str(tr.iloc[idx[i][0]]["output"])
    if encoder is not None:
        del encoder; torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("unsloth/qwen2.5-7b-instruct")
    llm = LLM(model="unsloth/qwen2.5-7b-instruct", dtype="bfloat16",
              gpu_memory_utilization=0.80, max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
        q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000], cand=str(r["text"])[:3000])}],
        tokenize=False, add_generation_prompt=True) for _, r in samples.iterrows()]
    outs = llm.generate(prompts, sp)
    samples["judge_pseudo"] = [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
                               for o in outs]

    picks = {}
    for (sid, s), grp in samples.groupby(["ID", "subset"], sort=False):
        cnts = [Counter(WORD_RE.findall(str(t).lower())) for t in grp.text]
        k = len(cnts)
        cons = np.array([np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i]) for i in range(k)])
        jp = grp.judge_pseudo.to_numpy().astype(float)
        picks[sid] = grp.text.tolist()[int(np.argmax(jp + 0.01 * cons))]

    base = pd.read_csv(SUB / "submission_v24_persubset.csv")
    mask = base.ID.isin(picks)
    assert mask.sum() == len(picks), (mask.sum(), len(picks))
    newllm = base.loc[mask, "ID"].map(picks)
    changed = (newllm != base.loc[mask, "TargetLLM"]).sum()
    base.loc[mask, "TargetLLM"] = newllm
    assert base.TargetLLM.notna().all() and (base.TargetLLM.str.strip() != "").all()
    assert len(base) == 2618
    out = SUB / "submission_v24_judgecol.csv"
    base.to_csv(out, index=False)
    print(f"wrote {out}: TargetLLM changed on {changed}/{mask.sum()} Eng_Gha+Eng_Eth rows")


if __name__ == "__main__":
    main()
