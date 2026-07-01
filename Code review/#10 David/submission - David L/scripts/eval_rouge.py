"""Reusable ROUGE evaluation for the Zindi multilingual health QA challenge.

Approximates the public-leaderboard score:
    score = 0.37 * ROUGE-1 F1 + 0.37 * ROUGE-L F1 + 0.26 * LLM-judge
We can't run the LLM judge offline, so the helper reports R1+RL only as a
proxy (renormalised to 0.5/0.5). When we have judge proxies later we'll
extend this.

Uses a UNICODE-AWARE tokenizer so Amharic (Ge'ez script) and Akan/Luganda
diacritic chars (ɛ, ɔ, ŋ, …) are scored correctly. The stock
rouge_score.DefaultTokenizer regexes on `[a-z0-9]+` and would silently drop
all non-ASCII tokens — which collapsed Amharic R1 to 0.025 in the first
retrieval baseline run.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer


_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


class UnicodeTokenizer:
    """Lowercase + unicode-word-character tokenizer (no stemming)."""

    def tokenize(self, text: str) -> list[str]:
        return _WORD_RE.findall(text.lower())


def _new_scorer() -> rouge_scorer.RougeScorer:
    return rouge_scorer.RougeScorer(
        ["rouge1", "rougeL"], use_stemmer=False, tokenizer=UnicodeTokenizer()
    )


def score_pairs(refs: list[str], preds: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (r1_f1, rl_f1) arrays."""
    scorer = _new_scorer()
    r1 = np.empty(len(refs), dtype=np.float32)
    rl = np.empty(len(refs), dtype=np.float32)
    for i, (ref, pred) in enumerate(zip(refs, preds)):
        ref_s = "" if ref is None else str(ref)
        pred_s = "" if pred is None else str(pred)
        s = scorer.score(ref_s, pred_s)
        r1[i] = s["rouge1"].fmeasure
        rl[i] = s["rougeL"].fmeasure
    return r1, rl


@dataclass
class RougeReport:
    r1_f1: float
    rl_f1: float
    proxy: float  # 0.5*r1 + 0.5*rl (LLM-judge unmodeled)
    per_lang: pd.DataFrame  # subset, n, r1, rl, proxy

    def __str__(self) -> str:
        head = (
            f"R1 F1 = {self.r1_f1:.4f}   RL F1 = {self.rl_f1:.4f}   "
            f"proxy (R1+RL/2) = {self.proxy:.4f}"
        )
        return head + "\n" + self.per_lang.round(4).to_string(index=False)


def evaluate(df_val: pd.DataFrame, preds: list[str]) -> RougeReport:
    """df_val must have columns: subset, output. preds aligned by row order."""
    refs = df_val["output"].astype(str).tolist()
    r1, rl = score_pairs(refs, preds)
    proxy = 0.5 * r1 + 0.5 * rl

    rows = []
    for lang, idx in df_val.groupby("subset").groups.items():
        idx = list(idx)
        rows.append(
            {
                "subset": lang,
                "n": len(idx),
                "r1": float(r1[idx].mean()),
                "rl": float(rl[idx].mean()),
                "proxy": float(proxy[idx].mean()),
            }
        )
    per_lang = pd.DataFrame(rows).sort_values("subset").reset_index(drop=True)

    return RougeReport(
        r1_f1=float(r1.mean()),
        rl_f1=float(rl.mean()),
        proxy=float(proxy.mean()),
        per_lang=per_lang,
    )
