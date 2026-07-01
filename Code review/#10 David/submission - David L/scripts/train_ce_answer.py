"""Answer-side cross-encoder reranker for Lug_Uga (and others).

Unlike train_ce_reranker.py (which scores query<->candidate-QUESTION
similarity), this scores query<->candidate-ANSWER directly:
  input  = (train question i, candidate ANSWER j)
  label  = ROUGE proxy of answer j vs query i's gold (= ROUGE(a_j, a_i))
Motivation (exp_lug_deep): the fused top-K candidates have near-identical
questions, so question-similarity can't discriminate; the answer content is
the discriminator, and consensus is a negative signal (exp_lug_push) so it
must be learned. AfroXLMR-76L reads Luganda answers.

Saves ce_ans_scores_val_<s>.npy and reports answer-CE-only + blends with the
existing question-CE (ce_scores_val_<s>.npy) and R/X/A.

Usage:
  python train_ce_answer.py --subset Lug_Uga --epochs 1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from eval_rouge import score_pairs
from exp_blend_select import single_source_candidates

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
BEST = {"Lug_Uga": 0.6642}


class PairData(Dataset):
    def __init__(self, q, c, y):
        self.q, self.c, self.y = q, c, y

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        return self.q[i], self.c[i], self.y[i]


def build_loo_pairs_ans(train, s, cand, dev):
    f = CACHE / f"ce_ans_loo_pairs_{s}_c{cand}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    tr = train[train.subset == s].reset_index(drop=True)
    _, topc, _ = single_source_candidates(train, tr, s, "trainloo", cand + 1, dev, "fused")
    trq = tr["input"].astype(str).to_numpy()
    tra = tr["output"].astype(str).to_numpy()
    qs, cs, refs, preds = [], [], [], []
    for i in range(len(tr)):
        for j in topc[i]:
            if j == i:
                continue
            qs.append(trq[i]); cs.append(tra[j])          # candidate = ANSWER j
            refs.append(str(tra[i])); preds.append(str(tra[j]))
    r1, rl = score_pairs(refs, preds)
    df = pd.DataFrame({"q": qs, "c": cs, "y": (0.5 * (r1 + rl)).astype(np.float32)})
    df.to_parquet(f)
    return df


def nr(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="Lug_Uga")
    ap.add_argument("--model", default="Davlan/afro-xlmr-large-76L")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--cand-train", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    s = args.subset; dev = "cuda"

    train = pd.read_csv(DATA / "Train.csv"); val = pd.read_csv(DATA / "Val.csv")
    print("Building answer LOO pairs ...", flush=True)
    pairs = build_loo_pairs_ans(train, s, args.cand_train, dev)
    print(f"  {len(pairs)} pairs, label mean={pairs.y.mean():.3f}", flush=True)

    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, problem_type="regression").to(dev)
    model.gradient_checkpointing_enable()

    ds = PairData(pairs.q.tolist(), pairs.c.tolist(), pairs.y.to_numpy())
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)

    model.train(); t0 = time.time(); step = 0
    for ep in range(args.epochs):
        for q, c, y in dl:
            enc = tok(list(q), list(c), truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc).logits.squeeze(-1)
                loss = torch.nn.functional.mse_loss(out.float(), y.float().to(dev))
            loss.backward(); opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 200 == 0:
                print(f"  step {step}/{steps} loss={loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    ckpt = OUT / "adapters" / f"ce_ans_{s.lower()}_afroxlmr"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
    print(f"Saved answer-CE -> {ckpt}", flush=True)

    # ---- score val candidates (q, candidate ANSWER) ----
    zname = f"blend_scores_val40_{s}.npz" if (CACHE / f"blend_scores_val40_{s}.npz").exists() \
        else f"blend_scores_val_{s}.npz"
    z = np.load(CACHE / zname); topc = z["topc"]
    tr = train[train.subset == s].reset_index(drop=True)
    vq = val[val.subset == s].reset_index(drop=True)
    tra = tr["output"].astype(str).to_numpy()
    nq, C = topc.shape
    qs = vq["input"].astype(str).tolist()
    flat = [(qs[i], str(tra[topc[i, a]])) for i in range(nq) for a in range(C)]
    model.eval(); scores = np.zeros((nq, C), dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, len(flat), 256):
            chunk = flat[b0:b0 + 256]
            enc = tok([x[0] for x in chunk], [x[1] for x in chunk], truncation=True,
                      max_length=args.max_len, padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc).logits.squeeze(-1)
            scores.reshape(-1)[b0:b0 + len(chunk)] = out.float().cpu().numpy()
    np.save(CACHE / f"ce_ans_scores_val_{s}.npy", scores)

    pf = CACHE / (f"rank_P_val40_{s}.npy" if "40" in zname else f"rank_P_val_{s}.npy")
    P = np.load(pf)
    qce = CACHE / f"ce_scores_val_{s}.npy"
    qCE = np.load(qce) if qce.exists() else None

    def ach(M): return P[np.arange(nq), M.argmax(1)].mean()
    An_, Rn_, Xn_ = nr(z["A"]), nr(z["R"]), nr(z["X"])
    ans = nr(scores)
    print(f"\nanswer-CE-only val: {ach(scores):.4f}  (deployed CE-blend {BEST.get(s,0):.4f}, oracle {P.max(1).mean():.4f})")
    if qCE is not None:
        qn = nr(qCE)
        best = (None, 0)
        gg = np.arange(0, 1.01, 0.1)
        for wq in gg:
            for wa in gg:
                if wq + wa > 1.01: continue
                for wA in gg:
                    if wq + wa + wA > 1.01: continue
                    rem = 1 - wq - wa - wA
                    M = wq * qn + wa * ans + wA * An_ + rem * Rn_
                    v = ach(M)
                    if v > best[1]:
                        best = ((round(wq,1), round(wa,1), round(wA,1), round(rem,1)), v)
        print(f"blend best (qCE, aCE, A, R) = {best[0]} -> {best[1]:.4f}")


if __name__ == "__main__":
    main()
