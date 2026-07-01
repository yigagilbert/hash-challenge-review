"""Validate + deploy judge-augmented routing for Eng_Uga.

Eng_Uga was the only subset where the pseudo-judge feature lifted the
cross-fitted routing gain (base +0.0034 -> judge +0.0072; judge-only +0.0043).
It is also the subset where lexical-feature routing previously failed to
deploy due to a val/test routing-fraction shift (val 15% -> test 49% to gen).

This script trains the judge-augmented router on FULL val, then computes the
TEST routing fraction and compares it to val. If the fractions agree, the
feature-shift is gone and the routed test preds are safe to deploy. It saves
both the learned-router and the shift-immune judge-only routed test preds.

Usage:
  MKL_THREADING_LAYER=GNU python exp_router_judge_deploy.py
"""
from __future__ import annotations

import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval_rouge import score_pairs
from exp_router import CONF, features
from judge_proxy import PROMPT

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
S = "Eng_Uga"


def judge_scores(q, ref, cand, tok, llm, sp):
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(q=str(qq)[:2000], ref=str(rr)[:3000], cand=str(cc)[:3000])}],
        tokenize=False, add_generation_prompt=True) for qq, rr, cc in zip(q, ref, cand)]
    outs = llm.generate(prompts, sp)
    return np.array([(int(m.group()) if (m := re.search(r"[1-5]", o.outputs[0].text)) else 1)
                     for o in outs], dtype=np.float32)


def main():
    cf = CONF[S]
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    pool = pd.concat([train, val[train.columns]], ignore_index=True)
    trn = train[train.subset == S].reset_index(drop=True)
    pool_s = pool[pool.subset == S].reset_index(drop=True)

    # ---- VAL ----
    vq = val[val.subset == S].reset_index(drop=True)
    vids = vq["ID"]
    gold = vq["output"].astype(str).tolist()
    gv = pd.read_csv(OUT / cf["genv"][0]).set_index("ID")[cf["genv"][1]].reindex(vids).astype(str).tolist()
    sv = pd.read_csv(OUT / cf["selv"]).set_index("ID")["pred"].reindex(vids).astype(str).tolist()
    g_r1, g_rl = score_pairs(gold, gv); s_r1, s_rl = score_pairs(gold, sv)
    Pg, Ps = 0.5 * (g_r1 + g_rl), 0.5 * (s_r1 + s_rl)
    delta = Pg - Ps
    zv = dict(np.load(CACHE / f"blend_scores_val_{S}.npz"))
    Fv_base = features(zv, trn["output"].astype(str).to_numpy(),
                       vq["input"].astype(str).tolist(), gv, sv)
    jc = pd.read_csv(OUT / "router_judge_cache.csv")
    jc = jc[jc.subset == S].pivot_table(index="ID", columns="which", values="judge", aggfunc="first").reindex(vids)
    jg_v, js_v = jc["gen"].to_numpy(np.float32), jc["sel"].to_numpy(np.float32)
    Fv = np.column_stack([Fv_base, jg_v, js_v, jg_v - js_v])

    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          min_child_samples=30, random_state=0, verbose=-1)
    m.fit(Fv, delta)
    val_frac_learned = float(np.mean(m.predict(Fv) > 0))
    val_frac_jonly = float(np.mean((jg_v - js_v) > 0))

    # ---- TEST ----
    tq = test[test.subset == S].reset_index(drop=True)
    tids = tq["ID"]
    gt = pd.read_csv(OUT / cf["gent"]).set_index("ID")["pred"].reindex(tids).astype(str).tolist()
    st = pd.read_csv(OUT / cf["selt"]).set_index("ID")["pred"].reindex(tids).astype(str).tolist()
    zt = dict(np.load(CACHE / f"blend_scores_{cf['pool20']}_{S}.npz"))
    pool_ans = pool_s["output"].astype(str).to_numpy()
    Ft_base = features(zt, pool_ans, tq["input"].astype(str).tolist(), gt, st)
    ref_t = [str(pool_ans[zt["topc"][i, 0]]) for i in range(len(tq))]

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained("unsloth/qwen2.5-7b-instruct")
    llm = LLM(model="unsloth/qwen2.5-7b-instruct", dtype="bfloat16",
              gpu_memory_utilization=0.80, max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    qlist = tq["input"].astype(str).tolist()
    jg_t = judge_scores(qlist, ref_t, gt, tok, llm, sp)
    js_t = judge_scores(qlist, ref_t, st, tok, llm, sp)
    del llm; torch.cuda.empty_cache()

    Ft = np.column_stack([Ft_base, jg_t, js_t, jg_t - js_t])
    d = m.predict(Ft)
    test_frac_learned = float(np.mean(d > 0))
    test_frac_jonly = float(np.mean((jg_t - js_t) > 0))

    picks_learned = [gt[i] if d[i] > 0 else st[i] for i in range(len(tq))]
    picks_jonly = [gt[i] if (jg_t[i] - js_t[i]) > 0 else st[i] for i in range(len(tq))]
    pd.DataFrame({"ID": tids, "subset": S, "pred": picks_learned,
                  "jg": jg_t, "js": js_t, "dpred": d}).to_csv(
        OUT / "test_pred_router_judge_Eng_Uga.csv", index=False)
    pd.DataFrame({"ID": tids, "subset": S, "pred": picks_jonly}).to_csv(
        OUT / "test_pred_router_jonly_Eng_Uga.csv", index=False)
    np.savez(OUT / "router_judge_test_Eng_Uga.npz", jg_t=jg_t, js_t=js_t, dpred=d)

    print(f"VAL  gen_frac: learned={val_frac_learned:.3f}  jonly={val_frac_jonly:.3f}")
    print(f"TEST gen_frac: learned={test_frac_learned:.3f}  jonly={test_frac_jonly:.3f}")
    print(f"val routed gains: base/judge/jonly already in exp_router_judge_report.csv")
    n_diff_learned = sum(picks_learned[i] != st[i] for i in range(len(tq)))
    n_diff_jonly = sum(picks_jonly[i] != st[i] for i in range(len(tq)))
    print(f"test rows changed vs deployed sel: learned={n_diff_learned}/{len(tq)} jonly={n_diff_jonly}/{len(tq)}")
    print("STABILITY: deploy only if TEST gen_frac ~= VAL gen_frac (no shift)")


if __name__ == "__main__":
    main()
