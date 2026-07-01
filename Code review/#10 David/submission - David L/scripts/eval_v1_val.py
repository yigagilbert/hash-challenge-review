"""Evaluate v1 generation predictions on Val and compare to retrieval baseline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from eval_rouge import evaluate

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"


def main() -> None:
    val = pd.read_csv(DATA_DIR / "Val.csv")
    gen = pd.read_csv(OUT_DIR / "pred_v1_val.csv")
    hyb = pd.read_csv(OUT_DIR / "val_pred_hybrid_tfidf_labse_per_lang.csv")

    print("Sample v1 generations:")
    for lang in ["Aka_Gha", "Amh_Eth", "Eng_Gha", "Lug_Uga"]:
        ex = gen[gen["subset"] == lang].iloc[0]
        gold = val.set_index("ID").loc[ex["ID"], "output"]
        print(f"\n  --- [{lang}] {ex['ID']} ---")
        print(f"  GEN  : {str(ex['pred'])[:240]}")
        print(f"  GOLD : {str(gold)[:240]}")

    # Align
    merged_gen = val[["ID", "subset", "output"]].merge(gen[["ID", "pred"]], on="ID", how="left")
    merged_hyb = val[["ID", "subset", "output"]].merge(hyb[["ID", "pred"]], on="ID", how="left")

    print("\n=== Aya v1 (greedy) ROUGE on Val ===")
    rep_g = evaluate(merged_gen, merged_gen["pred"].fillna("").astype(str).tolist())
    print(rep_g)

    print("\n=== Hybrid retrieval ROUGE on Val (recap) ===")
    rep_h = evaluate(merged_hyb, merged_hyb["pred"].fillna("").astype(str).tolist())
    print(rep_h)

    print("\n=== Per-subset proxy comparison (gen v1 - hybrid) ===")
    cmp = rep_g.per_lang.merge(rep_h.per_lang, on="subset", suffixes=("_gen", "_hyb"))
    cmp["delta_proxy"] = cmp["proxy_gen"] - cmp["proxy_hyb"]
    cmp["winner"] = cmp.apply(lambda r: "gen" if r["delta_proxy"] > 0 else "hyb", axis=1)
    print(cmp[["subset", "n_gen", "proxy_gen", "proxy_hyb", "delta_proxy", "winner"]].round(4).to_string(index=False))

    # save
    cmp.to_csv(OUT_DIR / "compare_v1gen_vs_hybrid.csv", index=False)
    with open(OUT_DIR / "compare_v1gen_vs_hybrid.txt", "w") as f:
        f.write("Aya v1 (greedy):\n" + str(rep_g) + "\n\n")
        f.write("Hybrid retrieval:\n" + str(rep_h) + "\n\n")
        f.write("Comparison:\n" + cmp.round(4).to_string(index=False) + "\n")


if __name__ == "__main__":
    main()
