"""Make Mistral-Nemo SFT data: merge the system message into the user message.

Mistral-Nemo's chat template DROPS the system role (verified), unlike
Qwen/Gemma which keep or merge it. Our system message carries the key
"answer in <lang>, match the example style/length, no disclaimers"
instruction, so we prepend it to the user content and drop the system role.
Inference (exp_mbr_decode --model ...mistral...) does the same merge so train
and test prompts match.

Outputs: sft_data/train_qwen_rag_mistral.jsonl, val_qwen_rag_mistral.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"


def merge(path_in, path_out):
    n = 0
    with open(path_in) as fi, open(path_out, "w") as fo:
        for line in fi:
            r = json.loads(line)
            msgs = r["messages"]
            sysm = next((m["content"] for m in msgs if m["role"] == "system"), "")
            userm = next(m["content"] for m in msgs if m["role"] == "user")
            asst = next(m["content"] for m in msgs if m["role"] == "assistant")
            merged_user = (sysm + "\n\n" + userm) if sysm else userm
            fo.write(json.dumps({"messages": [
                {"role": "user", "content": merged_user},
                {"role": "assistant", "content": asst},
            ]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {path_out}: {n} rows (system merged into user)")


def main():
    merge(SFT / "train_qwen_rag.jsonl", SFT / "train_qwen_rag_mistral.jsonl")
    merge(SFT / "val_qwen_rag.jsonl", SFT / "val_qwen_rag_mistral.jsonl")


if __name__ == "__main__":
    main()
