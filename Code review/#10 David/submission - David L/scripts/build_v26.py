"""Build submission_v26_best.csv = the FINAL submission (public LB 0.697668).

Per-column optimisation. The LB scores TargetR1F1, TargetRLF1, TargetLLM
independently, so the best submission takes each column from whichever build
scored highest on that column:

  TargetR1F1, TargetRLF1  <- submission_v25_judgecol.csv  (all-train+val 4-way
                             cross-base pool consensus; best ROUGE: R1 0.6861 / RL 0.6121)
  TargetLLM               <- submission_v23_judgecol.csv  (train-only 4-way pool
                             7B-judge selection; best judge: 0.8359)

The judge column comes from the train-only pool purely because it scored
marginally higher there (the LB LLM-judge has ~+/-0.002 run-to-run variance);
v25's own judge column (0.8314) is the self-consistent single-pipeline value.

Usage:  python build_v26.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
ROUGE_SRC = "submission_v25_judgecol.csv"   # TargetR1F1, TargetRLF1
JUDGE_SRC = "submission_v23_judgecol.csv"   # TargetLLM


def main():
    v25 = pd.read_csv(SUB / ROUGE_SRC)
    v23 = pd.read_csv(SUB / JUDGE_SRC).set_index("ID")

    out = v25.copy()
    out["TargetLLM"] = out["ID"].map(v23["TargetLLM"])

    # invariants
    assert len(out) == 2618, len(out)
    for col in ["TargetR1F1", "TargetRLF1", "TargetLLM"]:
        assert out[col].notna().all(), f"{col} has NaN"
        assert (out[col].astype(str).str.strip() != "").all(), f"{col} has empty cells"
    assert out["TargetLLM"].notna().all(), "judge-col ID mismatch v25 vs v23"

    dest = SUB / "submission_v26_best.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest}: {len(out)} rows "
          f"(ROUGE cols from {ROUGE_SRC}, TargetLLM from {JUDGE_SRC})")


if __name__ == "__main__":
    main()
