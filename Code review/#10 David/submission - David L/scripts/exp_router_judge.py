"""Per-question router (gen vs sel) WITH pseudo-judge quality features.

Extends exp_router.py: in addition to the lexical/score features, rate both
the gen answer and the sel answer against the top-1 retrieved pseudo-reference
with the 7B judge, and add {judge_gen, judge_sel, judge_gen - judge_sel} to the
feature set. The hypothesis: a learned quality estimate predicts the gen-vs-sel
ROUGE delta where lexical/score features could not (router historically learned
only Aka_Gha +0.0106, Eng_Uga +0.0034).

Honest test of the judge signal: the cross-fit label is the TRUE ROUGE delta
(Pg - Ps), so an uninformative / same-rater-biased judge feature simply fails
to lift the cross-fitted gain (and we drop it). Judge scores are cached to
outputs/router_judge_cache.csv so the GPU pass runs once.

Usage:
  MKL_THREADING_LAYER=GNU python exp_router_judge.py
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval_rouge import score_pairs
from exp_router import CONF, features, uf1, wc, toks  # reuse baseline pieces
from judge_proxy import PROMPT

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
JUDGE_CACHE = OUT / "router_judge_cache.csv"


def gather_pairs():
    """Build the per-question gen/sel preds + pseudo-ref for every subset.
    Returns dict subset -> DataFrame(ID, q, gen, sel, ref, Pg, Ps)."""
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    data = {}
    for s, cf in CONF.items():
        vq = val[val.subset == s].reset_index(drop=True)
        ids = vq["ID"]
        gold = vq["output"].astype(str).tolist()
        gv = pd.read_csv(OUT / cf["genv"][0]).set_index("ID")[cf["genv"][1]].reindex(ids).astype(str).tolist()
        sv = pd.read_csv(OUT / cf["selv"]).set_index("ID")["pred"].reindex(ids).astype(str).tolist()
        zv = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
        trn = train[train.subset == s].reset_index(drop=True)
        pool_ans = trn["output"].astype(str).to_numpy()
        ref = [str(pool_ans[zv["topc"][i, 0]]) for i in range(len(vq))]  # top-1 retrieved
        g_r1, g_rl = score_pairs(gold, gv)
        s_r1, s_rl = score_pairs(gold, sv)
        data[s] = pd.DataFrame({
            "ID": ids, "subset": s, "q": vq["input"].astype(str).tolist(),
            "gen": gv, "sel": sv, "ref": ref,
            "Pg": 0.5 * (g_r1 + g_rl), "Ps": 0.5 * (s_r1 + s_rl),
        })
    return data


def run_judge(data):
    """Rate gen and sel against ref for all questions; cache results."""
    if JUDGE_CACHE.exists():
        cached = pd.read_csv(JUDGE_CACHE)
        print(f"loaded judge cache: {len(cached)} rows", flush=True)
        return cached

    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    rows = []
    for s, df in data.items():
        for which in ("gen", "sel"):
            for _, r in df.iterrows():
                rows.append({"ID": r.ID, "subset": s, "which": which,
                             "q": r.q, "ref": r.ref, "cand": r[which]})
    jdf = pd.DataFrame(rows)

    tok = AutoTokenizer.from_pretrained("unsloth/qwen2.5-7b-instruct")
    llm = LLM(model="unsloth/qwen2.5-7b-instruct", dtype="bfloat16",
              gpu_memory_utilization=0.80, max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(
            q=str(r.q)[:2000], ref=str(r.ref)[:3000], cand=str(r.cand)[:3000])}],
        tokenize=False, add_generation_prompt=True) for _, r in jdf.iterrows()]
    outs = llm.generate(prompts, sp)
    jdf["judge"] = [(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
                    for o in outs]
    jdf[["ID", "subset", "which", "judge"]].to_csv(JUDGE_CACHE, index=False)
    del llm
    torch.cuda.empty_cache()
    print(f"judged {len(jdf)} pairs -> {JUDGE_CACHE}", flush=True)
    return jdf[["ID", "subset", "which", "judge"]]


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    rng = np.random.RandomState(0)

    data = gather_pairs()
    judged = run_judge(data)
    jpiv = judged.pivot_table(index=["ID", "subset"], columns="which",
                              values="judge", aggfunc="first").reset_index()
    jpiv.columns.name = None

    report = []
    for s, cf in CONF.items():
        vq = val[val.subset == s].reset_index(drop=True)
        ids = vq["ID"]
        df = data[s]
        Pg, Ps = df["Pg"].to_numpy(), df["Ps"].to_numpy()
        delta = Pg - Ps

        zv = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
        trn = train[train.subset == s].reset_index(drop=True)
        Fbase = features(zv, trn["output"].astype(str).to_numpy(),
                         vq["input"].astype(str).tolist(),
                         df["gen"].tolist(), df["sel"].tolist())

        jm = jpiv[jpiv.subset == s].set_index("ID").reindex(ids)
        jg = jm["gen"].to_numpy(dtype=np.float32)
        js = jm["sel"].to_numpy(dtype=np.float32)
        Fjudge = np.column_stack([jg, js, jg - js])

        nq = len(vq)
        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]

        def cross_fit(F):
            pred = np.zeros(nq, dtype=np.float32)
            for k in (0, 1):
                m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                      num_leaves=31, min_child_samples=30,
                                      random_state=0, verbose=-1)
                m.fit(F[folds[1 - k]], delta[folds[1 - k]])
                pred[folds[k]] = m.predict(F[folds[k]])
            return np.where(pred > 0, Pg, Ps).mean(), float(np.mean(pred > 0))

        single = max(Pg.mean(), Ps.mean())
        oracle = np.maximum(Pg, Ps).mean()
        routed_base, frac_base = cross_fit(Fbase)
        routed_judge, frac_judge = cross_fit(np.column_stack([Fbase, Fjudge]))
        # judge-only: does the raw quality delta alone route well?
        routed_jonly = np.where((jg - js) > 0, Pg, Ps).mean()

        report.append({
            "subset": s, "gen": Pg.mean(), "sel": Ps.mean(), "single": single,
            "base_cv": routed_base, "base_gain": routed_base - single,
            "judge_cv": routed_judge, "judge_gain": routed_judge - single,
            "jonly": routed_jonly, "jonly_gain": routed_jonly - single,
            "oracle": oracle, "frac_gen_judge": frac_judge,
        })
        print(f"{s:8s} single={single:.4f} base={routed_base:.4f}({routed_base-single:+.4f}) "
              f"judge={routed_judge:.4f}({routed_judge-single:+.4f}) "
              f"jonly={routed_jonly:.4f}({routed_jonly-single:+.4f}) "
              f"oracle={oracle:.4f} fgen={frac_judge:.2f}", flush=True)

    rep = pd.DataFrame(report)
    rep.to_csv(OUT / "exp_router_judge_report.csv", index=False)
    print("\n", rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
