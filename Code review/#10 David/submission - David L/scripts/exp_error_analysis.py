"""Val-set error analysis for the current-best (v17) per-subset approach.

Assembles current-best val predictions per subset:
  gen  (Aka_Gha, Eng_Gha, Eng_Eth): cross-base pooled consensus pick
       (Qwen2.5-14B n32 + Qwen3-14B n16, mbr_self)
  sel  (Eng_Ken, Eng_Uga, Swa_Ken): ranker2_v5; (Lug_Uga, Amh_Eth): blend_v4
       [Lug deployed is CE-blend 0.664 > blend 0.605 — flagged]

Then tests, per subset, WHY it is weak:
  - R1 precision vs recall  -> paraphrase penalty (balanced) vs too-short (low R)
                               vs too-long (low P)
  - pred length / gold length ratio -> length miscalibration
  - proxy distribution (p10/p50/p90, frac<0.2 fail, frac>0.7 win) -> bimodality
  - oracle gap:
      gen  -> best-sample proxy (generation ceiling + selection headroom)
      sel  -> rank_P.max (selection ceiling); top-1 retrieval baseline
  - sel gold-AMBIGUITY: near-dup train question (q-uF1>0.7) whose answer scores
    low (<0.5) -> same question, different gold -> unlearnable cap
  - sel RETRIEVAL-MISS: oracle@C < 0.2 -> no good candidate in pool (content gap)
  - within-subset corr(proxy, gold_len) -> does longer gold drive failure
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

from eval_rouge import UnicodeTokenizer

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
GEN = ["Aka_Gha", "Eng_Gha", "Eng_Eth"]
SEL = ["Eng_Ken", "Eng_Uga", "Swa_Ken", "Lug_Uga", "Amh_Eth"]
ALL = GEN + SEL

_scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False, tokenizer=UnicodeTokenizer())


def wc(t):
    return len(WORD_RE.findall(str(t)))


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    if not inter:
        return 0.0
    p, r = inter / n2, inter / n1
    return 2 * p * r / (p + r)


def rouge_detail(refs, preds):
    """Return arrays: r1f, r1p, r1r, rlf, proxy."""
    n = len(refs)
    r1f = np.zeros(n); r1p = np.zeros(n); r1r = np.zeros(n); rlf = np.zeros(n)
    for i, (ref, pred) in enumerate(zip(refs, preds)):
        s = _scorer.score("" if ref is None else str(ref), "" if pred is None else str(pred))
        r1f[i] = s["rouge1"].fmeasure; r1p[i] = s["rouge1"].precision; r1r[i] = s["rouge1"].recall
        rlf[i] = s["rougeL"].fmeasure
    return r1f, r1p, r1r, rlf, 0.5 * (r1f + rlf)


def consensus_pick(samples):
    cs = [toks(x) for x in samples]; k = len(cs)
    if k == 1:
        return 0
    best_i, best_u = 0, -1.0
    for i in range(k):
        u = np.mean([uf1(cs[i], cs[j]) for j in range(k) if j != i])
        if u > best_u:
            best_u, best_i = u, i
    return best_i


def gen_preds_and_oracle(s, vq, gold_by_id):
    q25 = pd.read_csv(OUT / "mbr_samples_14b_val_n32.csv")
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_14b_val_n16.csv")
    q25 = q25[q25.subset == s]; q3 = q3[q3.subset == s]
    g25 = {i: g.text.astype(str).tolist() for i, g in q25.groupby("ID")}
    g3 = {i: g.text.astype(str).tolist() for i, g in q3.groupby("ID")}
    ids = [i for i in vq.ID if i in g25 and i in g3]
    preds, oracle, n25, n3 = [], [], 0, 0
    for sid in ids:
        pool = g25[sid] + g3[sid]
        pick = consensus_pick(pool)
        preds.append(pool[pick])
        n25 += pick < len(g25[sid]); n3 += pick >= len(g25[sid])
        r1f, _, _, rlf, prox = rouge_detail([gold_by_id[sid]] * len(pool), pool)
        oracle.append(float(prox.max()))
    return ids, preds, np.array(oracle), (n25, n3)


def sel_preds(s, vq):
    src = "val_pred_ranker2_v5.csv" if s in ("Eng_Ken", "Eng_Uga", "Swa_Ken") else "val_pred_blend_v4.csv"
    df = pd.read_csv(OUT / src).set_index("ID")
    col = "pred"
    sub = df[df.subset == s] if "subset" in df.columns else df.loc[df.index.str.contains(s)]
    p = sub[col].reindex(vq.ID).astype(str)
    if p.isna().any():  # fallback
        df2 = pd.read_csv(OUT / "val_pred_blend_v4.csv").set_index("ID")
        p = p.fillna(df2[col].reindex(vq.ID).astype(str))
    return p.tolist(), src


def main():
    val = pd.read_csv(DATA / "Val.csv")
    train = pd.read_csv(DATA / "Train.csv")
    rows = []
    print("=" * 100)
    for s in ALL:
        vq = val[val.subset == s].reset_index(drop=True)
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        regime = "gen" if s in GEN else "sel"

        if regime == "gen":
            ids, preds, oracle, (n25, n3) = gen_preds_and_oracle(s, vq, gold_by_id)
            gold = [gold_by_id[i] for i in ids]
            src = "crossbase-pool"
        else:
            ids = vq.ID.tolist()
            preds, src = sel_preds(s, vq)
            gold = vq.output.astype(str).tolist()
            P = np.load(CACHE / f"rank_P_val_{s}.npy")  # (nq,C) per-candidate proxy
            oracle = P.max(axis=1)
            top1 = P[:, 0]

        r1f, r1p, r1r, rlf, prox = rouge_detail(gold, preds)
        gl = np.array([wc(g) for g in gold]); pl = np.array([wc(p) for p in preds])
        # within-subset length effect
        from scipy.stats import spearmanr
        rho = spearmanr(gl, prox).correlation if len(gl) > 5 else float("nan")

        rec = dict(subset=s, regime=regime, n=len(ids), src=src,
                   proxy=prox.mean(), r1f=r1f.mean(), rlf=rlf.mean(),
                   r1_P=r1p.mean(), r1_R=r1r.mean(),
                   gold_len=int(np.median(gl)), pred_len=int(np.median(pl)),
                   len_ratio=pl.mean() / max(gl.mean(), 1),
                   p10=np.quantile(prox, .1), p50=np.quantile(prox, .5), p90=np.quantile(prox, .9),
                   frac_fail=float((prox < 0.2).mean()), frac_win=float((prox > 0.7).mean()),
                   oracle=float(np.mean(oracle)), gap=float(np.mean(oracle) - prox.mean()),
                   corr_len=rho)
        rows.append(rec)

        print(f"\n### {s} [{regime}]  n={len(ids)}  src={src}")
        print(f"  proxy={prox.mean():.4f} (R1f={r1f.mean():.4f} RLf={rlf.mean():.4f}) | "
              f"R1 precision={r1p.mean():.3f} recall={r1r.mean():.3f}")
        print(f"  len: gold_med={int(np.median(gl))} pred_med={int(np.median(pl))} "
              f"pred/gold ratio={pl.mean()/max(gl.mean(),1):.2f} | corr(gold_len,proxy)={rho:+.3f}")
        print(f"  dist: p10={np.quantile(prox,.1):.3f} p50={np.quantile(prox,.5):.3f} "
              f"p90={np.quantile(prox,.9):.3f} | fail(<0.2)={100*(prox<0.2).mean():.0f}% "
              f"win(>0.7)={100*(prox>0.7).mean():.0f}%")
        print(f"  oracle={np.mean(oracle):.4f}  gap(oracle-achieved)={np.mean(oracle)-prox.mean():+.4f}")
        if regime == "gen":
            print(f"  consensus pick source: Qwen2.5={n25} Qwen3={n3} ({100*n3/(n25+n3):.0f}% Qwen3)")
        else:
            # ambiguity + retrieval-miss diagnostics
            z = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
            topc = z["topc"]
            tr = train[train.subset == s].reset_index(drop=True)
            trq = tr["input"].astype(str).to_numpy()
            qtok = [toks(q) for q in vq["input"].astype(str)]
            qsim_top1 = np.array([uf1(qtok[i], toks(trq[topc[i, 0]])) for i in range(len(vq))])
            ambiguous = (qsim_top1 > 0.7) & (top1 < 0.5)
            retr_miss = oracle < 0.2
            print(f"  top1-retrieval proxy={top1.mean():.4f}")
            print(f"  GOLD-AMBIGUITY (near-dup Q q-uF1>0.7 but answer<0.5): {100*ambiguous.mean():.0f}% of rows")
            print(f"  RETRIEVAL-MISS (oracle@C<0.2, no good candidate): {100*retr_miss.mean():.0f}% of rows")

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "exp_error_analysis.csv", index=False)
    # weighted loss contribution (val proxy gap from 1.0, weighted by n)
    rep["loss"] = (1 - rep["proxy"]) * rep["n"]
    rep["loss_share"] = rep["loss"] / rep["loss"].sum()
    rep["addressable"] = rep["gap"] * rep["n"]  # selection/decoding-addressable
    print("\n" + "=" * 100)
    print("LOSS CONCENTRATION (val, weighted by n):")
    print(rep[["subset", "regime", "n", "proxy", "oracle", "gap",
               "loss_share", "addressable"]].sort_values("loss", ascending=False).round(4).to_string(index=False))
    print(f"\ntotal addressable-by-better-selection (sum gap*n): {rep['addressable'].sum():.0f} proxy-points "
          f"({rep['addressable'].sum()/rep['n'].sum():.4f} avg over {rep['n'].sum()} val rows)")


if __name__ == "__main__":
    main()
