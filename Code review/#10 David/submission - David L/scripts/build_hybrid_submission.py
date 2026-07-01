"""Per-language hybrid: pick whichever retriever (TF-IDF char-wb 3-5 vs LaBSE)
scored higher per-subset on Val, then apply that choice to Test.

Reads pre-computed val/test predictions written by retrieval_tfidf.py and
retrieval_embed.py, evaluates each per-language on Val, takes the winner,
and emits a hybrid submission.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval_rouge import evaluate

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"

METHODS = {
    "tfidf": "tfidf_charwb_3_5",
    "labse": "emb_labse_per_lang",
}


def load_predictions() -> dict[str, dict[str, pd.DataFrame]]:
    """Returns {method_name: {'val': df, 'test_sub': df}}."""
    out = {}
    for name, tag in METHODS.items():
        val = pd.read_csv(OUT_DIR / f"val_pred_{tag}.csv")
        test_sub = pd.read_csv(SUB_DIR / f"submission_{tag}.csv")
        out[name] = {"val": val, "test_sub": test_sub}
    return out


def per_lang_rouge(val_gold: pd.DataFrame, val_pred: pd.DataFrame) -> pd.DataFrame:
    """Aligned ROUGE per subset."""
    merged = val_gold[["ID", "subset", "output"]].merge(val_pred[["ID", "pred"]], on="ID", how="left")
    rep = evaluate(merged, merged["pred"].fillna("").tolist())
    return rep.per_lang


def choose_best_per_lang(val_gold: pd.DataFrame, preds: dict[str, dict[str, pd.DataFrame]]) -> dict[str, str]:
    """For each subset, return the method_name with the highest (R1+RL)/2 on Val."""
    scores = {}
    for name, dct in preds.items():
        scores[name] = per_lang_rouge(val_gold, dct["val"])

    print("\nPer-language proxy by method:")
    head = "  subset       " + "".join(f"{m:>10s}" for m in METHODS) + "    winner"
    print(head)
    print("  " + "-" * (len(head) - 2))
    chosen = {}
    for lang in sorted(scores[next(iter(METHODS))]["subset"].unique()):
        method_proxies = {}
        for m in METHODS:
            row = scores[m].loc[scores[m]["subset"] == lang].iloc[0]
            method_proxies[m] = float(row["proxy"])
        winner = max(method_proxies, key=method_proxies.get)
        chosen[lang] = winner
        proxies_str = "".join(f"{method_proxies[m]:>10.4f}" for m in METHODS)
        print(f"  {lang:12s}{proxies_str}    {winner}")
    return chosen


def build_hybrid(
    val_gold: pd.DataFrame,
    test_template: pd.DataFrame,
    preds: dict[str, dict[str, pd.DataFrame]],
    chosen: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble hybrid val_pred and test submission DataFrames."""

    # Build per-row method assignment for val and test based on subset.
    def gather(df_split_name: str, target_df: pd.DataFrame, source_kind: str) -> pd.DataFrame:
        """source_kind: 'val' (uses 'pred' col) or 'test_sub' (uses target columns)."""
        # Build {ID -> pred} per method
        method_id_to_pred = {}
        for m, dct in preds.items():
            df = dct[source_kind]
            if source_kind == "val":
                method_id_to_pred[m] = dict(zip(df["ID"].astype(str), df["pred"].astype(str)))
            else:
                method_id_to_pred[m] = dict(zip(df["ID"].astype(str), df["TargetR1F1"].astype(str)))

        result_pred: list[str] = []
        for _id, sub in zip(target_df["ID"].astype(str), target_df["subset"]):
            m = chosen.get(sub, list(METHODS)[0])
            result_pred.append(method_id_to_pred[m].get(_id, ""))
        return pd.DataFrame(
            {
                "ID": target_df["ID"].values,
                "subset": target_df["subset"].values,
                "pred": result_pred,
            }
        )

    val_hybrid = gather("val", val_gold, "val")
    test_hybrid_pred = gather("test", test_template, "test_sub")

    sub = pd.DataFrame(
        {
            "ID": test_hybrid_pred["ID"].values,
            "TargetRLF1": test_hybrid_pred["pred"].values,
            "TargetR1F1": test_hybrid_pred["pred"].values,
            "TargetLLM": test_hybrid_pred["pred"].values,
        }
    )
    return val_hybrid, sub


def main() -> None:
    val = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")

    preds = load_predictions()
    chosen = choose_best_per_lang(val, preds)

    val_hybrid, sub = build_hybrid(val, test, preds, chosen)

    print("\n=== Hybrid VAL ROUGE ===")
    merged = val[["ID", "subset", "output"]].merge(val_hybrid[["ID", "pred"]], on="ID", how="left")
    rep = evaluate(merged, merged["pred"].fillna("").tolist())
    print(rep)

    tag = "hybrid_tfidf_labse_per_lang"
    val_hybrid.to_csv(OUT_DIR / f"val_pred_{tag}.csv", index=False)
    rep.per_lang.to_csv(OUT_DIR / f"val_score_{tag}.csv", index=False)
    with open(OUT_DIR / f"val_score_{tag}.txt", "w") as f:
        f.write(str(rep) + "\n")
        f.write("\nPer-lang method choice:\n")
        for k, v in chosen.items():
            f.write(f"  {k}: {v}\n")

    sub_path = SUB_DIR / f"submission_{tag}.csv"
    sub.to_csv(sub_path, index=False)

    sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
    assert len(sub) == len(sample)
    assert set(sub["ID"]) == set(sample["ID"])
    assert list(sub.columns) == list(sample.columns)
    print(f"\nWrote submission: {sub_path}  rows={len(sub)}  ✓ shape matches sample")


if __name__ == "__main__":
    main()
