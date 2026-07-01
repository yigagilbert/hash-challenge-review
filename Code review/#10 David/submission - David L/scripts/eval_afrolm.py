"""AfroLM semantic similarity metrics (offline proxy for the organisers'
AfroLM BertScore F1 check on top solutions).

Two variants:
  - afro_cos: cosine of masked-mean-pooled sentence embeddings (the metric
    as described by the organisers)
  - afro_bsf1: token-level BERTScore F1 (greedy max-cosine matching, no idf)

Run as a script: scores val_best_current.csv per subset, then checks whether
gen-subset MBR pick decisions change under AfroLM-based selection.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
MODEL = "bonadossou/afrolm_active_learning"
MAXLEN = 256  # AfroLM position embeddings: 258 → 256 usable tokens


class AfroLM:
    def __init__(self, device="cuda"):
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, texts, batch_size=128):
        """Returns (sentence_embs [n,768] L2-normed, list of token_embs [t,768] L2-normed)."""
        sents, toks = [], []
        for i in range(0, len(texts), batch_size):
            b = [str(t) if str(t).strip() else "." for t in texts[i:i + batch_size]]
            enc = self.tok(b, padding=True, truncation=True, max_length=MAXLEN,
                           return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state.float()
            m = enc.attention_mask.unsqueeze(-1).float()
            sent = (h * m).sum(1) / m.sum(1).clamp(min=1)
            sents.append(torch.nn.functional.normalize(sent, dim=-1).cpu())
            hn = torch.nn.functional.normalize(h, dim=-1)
            for j in range(len(b)):
                n = int(enc.attention_mask[j].sum())
                toks.append(hn[j, 1:n - 1].cpu())  # drop <s>, </s>
        return torch.cat(sents), toks

    @staticmethod
    def bertscore_f1(tok_a, tok_b):
        if not len(tok_a) or not len(tok_b):
            return 0.0
        sim = tok_a @ tok_b.T
        r = sim.max(dim=1).values.mean().item()   # recall over reference tokens
        p = sim.max(dim=0).values.mean().item()   # precision over candidate tokens
        return 2 * p * r / (p + r) if (p + r) else 0.0


def score_frame(afro, refs, cands, batch_size=128):
    se_r, te_r = afro.encode(refs, batch_size)
    se_c, te_c = afro.encode(cands, batch_size)
    cos = (se_r * se_c).sum(-1).numpy()
    bsf1 = np.array([AfroLM.bertscore_f1(a, b) for a, b in zip(te_r, te_c)])
    return cos, bsf1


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
    afro = AfroLM()

    # 1) baseline: current deployed val predictions
    cur = pd.read_csv(OUT / "val_best_current.csv")
    cos, bsf1 = score_frame(afro, cur.gold.astype(str).tolist(), cur.pred.astype(str).tolist())
    cur["afro_cos"], cur["afro_bsf1"] = cos, bsf1
    print("== current deployed val picks ==")
    print(cur.groupby("subset")[["afro_cos", "afro_bsf1", "proxy"]].mean().round(4).to_string())
    cur[["ID", "subset", "afro_cos", "afro_bsf1"]].to_csv(OUT / "afrolm_val_current.csv", index=False)

    # 2) gen subsets: does AfroLM-consensus selection beat lexical-consensus?
    samples = pd.read_csv(OUT / "mbr_samples_14b_val_n16.csv")
    val = pd.read_csv(DATA / "Val.csv")[["ID", "output"]]
    gold = dict(zip(val.ID, val.output.astype(str)))
    from eval_rouge import score_pairs
    g = [gold[i] for i in samples.ID]
    r1, rl = score_pairs(g, samples.text.astype(str).tolist())
    samples["r1"], samples["rl"] = r1, rl
    scos, sbs = score_frame(afro, g, samples.text.astype(str).tolist())
    samples["afro_cos"], samples["afro_bsf1"] = scos, sbs
    # sample-embedding consensus needs per-question pairwise sims
    se, _ = afro.encode(samples.text.astype(str).tolist())
    samples["_row"] = range(len(samples))

    rows = []
    for (sid, subset), grp in samples.groupby(["ID", "subset"], sort=False):
        cnts = [Counter(WORD_RE.findall(str(t).lower())) for t in grp.text]
        k = len(cnts)
        lex = np.array([np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i])
                        for i in range(k)])
        E = se[grp._row.to_numpy()]
        sim = (E @ E.T).numpy()
        np.fill_diagonal(sim, 0)
        sem = sim.sum(1) / (k - 1)
        for name, pick in (("lex_pick", int(lex.argmax())),
                           ("sem_pick", int(sem.argmax())),
                           ("mix_pick", int((0.5 * (lex - lex.mean()) / (lex.std() + 1e-9)
                                             + 0.5 * (sem - sem.mean()) / (sem.std() + 1e-9)).argmax()))):
            r = grp.iloc[pick]
            rows.append({"subset": subset, "policy": name, "r1": r.r1, "rl": r.rl,
                         "afro_cos": r.afro_cos, "afro_bsf1": r.afro_bsf1})
        best = grp.afro_bsf1.to_numpy().argmax()
        rows.append({"subset": subset, "policy": "oracle_afro",
                     "r1": grp.iloc[best].r1, "rl": grp.iloc[best].rl,
                     "afro_cos": grp.iloc[best].afro_cos, "afro_bsf1": grp.afro_bsf1.max()})
    rep = pd.DataFrame(rows).groupby(["subset", "policy"]).mean().round(4)
    print("\n== gen subsets: selection policy comparison ==")
    print(rep.to_string())


if __name__ == "__main__":
    main()
