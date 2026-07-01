"""TF-IDF nearest-neighbor retrieval baseline.

Per language (subset), fit a char-ngram TF-IDF on Train inputs, then for each
Val/Test query retrieve the most similar Train question and return that
Train row's `output` as the prediction.

Why char-ngrams: African languages and code-mixed questions often have
sparse word-level TF-IDF; char ngrams handle morphology and OOV better
across all 8 subsets uniformly without per-language tokenisers.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from eval_rouge import evaluate

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def fit_predict(
    train_q: list[str],
    train_a: list[str],
    query_q: list[str],
    *,
    analyzer: str = "char_wb",
    ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 1,
) -> tuple[list[str], np.ndarray]:
    """Returns (predicted_answers, top1_similarities)."""
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
    )
    Xtr = vec.fit_transform(train_q)
    Xq = vec.transform(query_q)
    # cosine via normalized linear_kernel; TfidfVectorizer is L2-normalized
    sims = linear_kernel(Xq, Xtr)  # (n_queries, n_train)
    top1 = sims.argmax(axis=1)
    top1_sim = sims[np.arange(sims.shape[0]), top1]
    preds = [train_a[i] for i in top1]
    return preds, top1_sim


def run_per_language(
    train: pd.DataFrame,
    queries: pd.DataFrame,
    *,
    analyzer: str = "char_wb",
    ngram_range: tuple[int, int] = (3, 5),
) -> pd.DataFrame:
    """For each subset present in queries, fit on train rows of that subset
    and predict. Returns DataFrame aligned to `queries` order with columns
    [ID, pred, top1_sim, subset]."""
    out = pd.DataFrame(
        {
            "ID": queries["ID"].values,
            "subset": queries["subset"].values,
            "pred": "",
            "top1_sim": 0.0,
        }
    )
    out["pred"] = out["pred"].astype(object)

    for lang in sorted(queries["subset"].unique()):
        tr = train[train["subset"] == lang]
        qz = queries[queries["subset"] == lang]
        if len(tr) == 0:
            print(f"  WARN: no train for {lang}, skipping ({len(qz)} queries)")
            continue
        t0 = time.time()
        preds, sims = fit_predict(
            tr["input"].astype(str).tolist(),
            tr["output"].astype(str).tolist(),
            qz["input"].astype(str).tolist(),
            analyzer=analyzer,
            ngram_range=ngram_range,
        )
        # write back in-order
        out.loc[qz.index, "pred"] = preds
        out.loc[qz.index, "top1_sim"] = sims
        print(
            f"  {lang:10s}  train={len(tr):>5d}  q={len(qz):>5d}  "
            f"top1_sim mean={sims.mean():.3f}  median={np.median(sims):.3f}  "
            f"({time.time()-t0:4.1f}s)"
        )
    return out


def to_submission(out: pd.DataFrame) -> pd.DataFrame:
    """Map our (ID,pred) into the SampleSubmission shape."""
    return pd.DataFrame(
        {
            "ID": out["ID"].values,
            "TargetRLF1": out["pred"].values,
            "TargetR1F1": out["pred"].values,
            "TargetLLM": out["pred"].values,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyzer", default="char_wb")
    ap.add_argument("--ngram-min", type=int, default=3)
    ap.add_argument("--ngram-max", type=int, default=5)
    ap.add_argument(
        "--tag",
        default="tfidf_charwb_3_5",
        help="suffix used in output filenames",
    )
    args = ap.parse_args()

    train = pd.read_csv(DATA_DIR / "Train.csv")
    val = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")

    print(f"\n=== TF-IDF retrieval :: analyzer={args.analyzer} ngrams=({args.ngram_min},{args.ngram_max}) ===")

    print("\n[VAL]")
    val_out = run_per_language(
        train,
        val,
        analyzer=args.analyzer,
        ngram_range=(args.ngram_min, args.ngram_max),
    )
    print("\nVAL ROUGE:")
    rep = evaluate(val, val_out["pred"].tolist())
    print(rep)
    val_out.to_csv(OUT_DIR / f"val_pred_{args.tag}.csv", index=False)
    rep.per_lang.to_csv(OUT_DIR / f"val_score_{args.tag}.csv", index=False)
    with open(OUT_DIR / f"val_score_{args.tag}.txt", "w") as f:
        f.write(str(rep) + "\n")

    print("\n[TEST]")
    test_out = run_per_language(
        train,
        test,
        analyzer=args.analyzer,
        ngram_range=(args.ngram_min, args.ngram_max),
    )
    sub = to_submission(test_out)
    sub_path = SUB_DIR / f"submission_{args.tag}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\nWrote submission: {sub_path}  rows={len(sub)}")

    # Sanity: must match SampleSubmission row count and ID set
    sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
    assert len(sub) == len(sample), f"row count mismatch {len(sub)} vs {len(sample)}"
    assert set(sub["ID"]) == set(sample["ID"]), "ID set mismatch"
    assert list(sub.columns) == list(sample.columns), f"col mismatch {list(sub.columns)} vs {list(sample.columns)}"
    print("Submission shape matches SampleSubmission.csv ✓")


if __name__ == "__main__":
    main()
