"""Format Train/Val into chat-message JSONL for SFT.

Schema per row: {"messages": [{"role": "system", ...}, {"role": "user", ...},
                              {"role": "assistant", ...}],
                 "ID": ..., "subset": ...}

The system prompt names the target language so the model is conditioned to
answer in the same language as the question. Assistant message holds the gold
answer (only for train/val splits — test has no answer).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs" / "sft_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LANG_NAME = {
    "Aka_Gha": "Akan (as spoken in Ghana)",
    "Amh_Eth": "Amharic",
    "Eng_Eth": "English (as used in Ethiopia)",
    "Eng_Gha": "English (as used in Ghana)",
    "Eng_Ken": "English (as used in Kenya)",
    "Eng_Uga": "English (as used in Uganda)",
    "Lug_Uga": "Luganda",
    "Swa_Ken": "Kiswahili",
}


def system_prompt(subset: str) -> str:
    lang = LANG_NAME.get(subset, subset)
    return (
        "You are a helpful, evidence-informed health information assistant for "
        "African communities. Answer the user's question in "
        f"{lang}. Use a clear, respectful, practical tone. Provide concrete, "
        "actionable guidance where appropriate. Match the depth and length of "
        "typical health-education answers in this language. Do not invent statistics; "
        "do not give individualised medical diagnoses. Output only the answer text."
    )


def to_messages(input_text: str, subset: str, output_text: str | None) -> list[dict]:
    msgs = [
        {"role": "system", "content": system_prompt(subset)},
        {"role": "user", "content": str(input_text).strip()},
    ]
    if output_text is not None:
        msgs.append({"role": "assistant", "content": str(output_text).strip()})
    return msgs


def write_jsonl(df: pd.DataFrame, path: Path, has_answer: bool) -> None:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            row = {
                "ID": r["ID"],
                "subset": r["subset"],
                "messages": to_messages(
                    r["input"], r["subset"], r["output"] if has_answer else None
                ),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"  wrote {n} rows -> {path}")


def main() -> None:
    train = pd.read_csv(DATA_DIR / "Train.csv")
    val = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")

    # Drop rows with empty input/output (data hygiene).
    for name, df, cols in [
        ("train", train, ["input", "output"]),
        ("val", val, ["input", "output"]),
        ("test", test, ["input"]),
    ]:
        before = len(df)
        df = df.dropna(subset=cols)
        df = df[df[cols].astype(str).apply(lambda c: c.str.strip().ne("")).all(axis=1)]
        if name == "train":
            train = df
        elif name == "val":
            val = df
        else:
            test = df
        print(f"  {name}: {before} -> {len(df)} rows after dropna/empty")

    write_jsonl(train, OUT_DIR / "train.jsonl", has_answer=True)
    write_jsonl(val, OUT_DIR / "val.jsonl", has_answer=True)
    write_jsonl(test, OUT_DIR / "test.jsonl", has_answer=False)

    # Length budget for inference: per-subset 95th-percentile answer tokens (whitespace).
    train["a_tokens"] = train["output"].astype(str).str.split().str.len()
    p95 = train.groupby("subset")["a_tokens"].quantile(0.95).round().astype(int)
    p50 = train.groupby("subset")["a_tokens"].quantile(0.50).round().astype(int)
    budget = pd.DataFrame({"p50_tokens": p50, "p95_tokens": p95})
    budget.to_csv(OUT_DIR / "answer_length_budget.csv")
    print("\nAnswer-length budget (whitespace tokens):")
    print(budget.to_string())


if __name__ == "__main__":
    main()
