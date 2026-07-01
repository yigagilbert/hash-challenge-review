"""Per-language ensemble between retrieval and any number of generation runs.

Inputs:
- a list of "candidate sources", each a (val_pred_csv, test_pred_csv, label) tuple
- the gold Val data

For each subset, evaluate every candidate on Val (R1+RL proxy), pick the
winner per subset, then assemble a submission CSV from each subset's
winning candidate's test predictions.

Usage:
    python3 build_ensemble_submission.py \
        --candidate solution/outputs/val_pred_hybrid_tfidf_labse_per_lang.csv \
                    solution/submissions/submission_hybrid_tfidf_labse_per_lang.csv hybrid_retrieval \
        --candidate solution/outputs/pred_v1_val.csv \
                    solution/submissions/submission_v1_test.csv aya_v1 \
        --tag ensemble_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eval_rouge import evaluate

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def load_candidate(val_csv: Path, test_csv: Path, label: str) -> dict:
    val = pd.read_csv(val_csv)
    if "pred" not in val.columns:
        # tolerate sample-submission-shaped val (uncommon)
        val = val.rename(columns={"TargetR1F1": "pred"})
    test = pd.read_csv(test_csv)
    if "pred" not in test.columns:
        # SampleSubmission-shaped CSV: identical content in three target cols
        test = pd.DataFrame(
            {
                "ID": test["ID"].values,
                "pred": test["TargetR1F1"].astype(str).values,
            }
        )
    return {"label": label, "val": val[["ID", "pred"]], "test": test[["ID", "pred"]]}


def per_lang_proxy(val_gold: pd.DataFrame, cand_val: pd.DataFrame) -> pd.DataFrame:
    merged = val_gold[["ID", "subset", "output"]].merge(cand_val, on="ID", how="left")
    rep = evaluate(merged, merged["pred"].fillna("").astype(str).tolist())
    return rep.per_lang


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidate",
        action="append",
        nargs=3,
        metavar=("VAL_CSV", "TEST_CSV", "LABEL"),
        required=True,
        help="Repeat for each candidate. VAL_CSV needs cols [ID,pred] (or sample-submission shape). TEST_CSV likewise.",
    )
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cands = [
        load_candidate(Path(v), Path(t), label) for v, t, label in args.candidate
    ]

    val_gold = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")

    # Score each candidate per subset.
    rows: list[pd.DataFrame] = []
    for c in cands:
        pl = per_lang_proxy(val_gold, c["val"])
        pl["candidate"] = c["label"]
        rows.append(pl)
    all_scores = pd.concat(rows, ignore_index=True)

    # Pick winner per subset by proxy.
    winners: dict[str, str] = {}
    print("\nPer-language winner (by R1+RL proxy on Val):")
    print(f"  {'subset':12s}  " + "".join(f"{c['label'][:14]:>16s}" for c in cands) + "    winner")
    for lang in sorted(all_scores["subset"].unique()):
        sub = all_scores[all_scores["subset"] == lang].set_index("candidate")
        row_text = "".join(f"{sub.loc[c['label'], 'proxy']:>16.4f}" for c in cands)
        win = sub["proxy"].idxmax()
        winners[lang] = win
        print(f"  {lang:12s}  {row_text}    {win}")

    # Build val and test predictions.
    label_to_val = {c["label"]: dict(zip(c["val"]["ID"].astype(str), c["val"]["pred"].astype(str))) for c in cands}
    label_to_test = {c["label"]: dict(zip(c["test"]["ID"].astype(str), c["test"]["pred"].astype(str))) for c in cands}

    def pick(_id: str, sub: str, store: dict) -> str:
        return store[winners[sub]].get(str(_id), "")

    val_assembled = pd.DataFrame({
        "ID": val_gold["ID"].values,
        "subset": val_gold["subset"].values,
        "pred": [pick(i, s, label_to_val) for i, s in zip(val_gold["ID"], val_gold["subset"])],
    })
    test_assembled = pd.DataFrame({
        "ID": test["ID"].values,
        "subset": test["subset"].values,
        "pred": [pick(i, s, label_to_test) for i, s in zip(test["ID"], test["subset"])],
    })

    # Final ROUGE on Val.
    rep = evaluate(
        val_gold[["ID", "subset", "output"]].merge(val_assembled[["ID", "pred"]], on="ID", how="left"),
        val_assembled["pred"].astype(str).tolist(),
    )
    print("\n=== Ensemble Val ROUGE ===")
    print(rep)

    val_assembled.to_csv(OUT_DIR / f"val_pred_{args.tag}.csv", index=False)
    rep.per_lang.to_csv(OUT_DIR / f"val_score_{args.tag}.csv", index=False)
    with open(OUT_DIR / f"val_score_{args.tag}.txt", "w") as f:
        f.write(str(rep) + "\n")
        f.write("\nPer-lang winner:\n")
        for k, v in winners.items():
            f.write(f"  {k}: {v}\n")

    sub = pd.DataFrame({
        "ID": test_assembled["ID"].values,
        "TargetRLF1": test_assembled["pred"].values,
        "TargetR1F1": test_assembled["pred"].values,
        "TargetLLM": test_assembled["pred"].values,
    })
    sub_path = SUB_DIR / f"submission_{args.tag}.csv"
    sub.to_csv(sub_path, index=False)

    sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
    assert len(sub) == len(sample)
    assert set(sub["ID"]) == set(sample["ID"])
    assert list(sub.columns) == list(sample.columns)
    print(f"\nWrote submission: {sub_path}")


if __name__ == "__main__":
    main()
