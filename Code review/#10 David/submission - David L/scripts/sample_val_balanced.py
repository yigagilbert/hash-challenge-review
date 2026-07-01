"""Write a balanced 80-row sample of Val (10 per subset) for fast smoke tests."""
from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT = DATA / "solution" / "outputs" / "sft_data"

ds = load_dataset("json", data_files=str(SFT / "val.jsonl"), split="train")
ds = ds.shuffle(seed=42)

per_lang = 10
buckets: dict[str, list] = {}
for r in ds:
    s = r["subset"]
    buckets.setdefault(s, [])
    if len(buckets[s]) < per_lang:
        buckets[s].append(r)

flat = []
for s in sorted(buckets):
    flat.extend(buckets[s])

out = SFT / "val_balanced80.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in flat:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(flat)} rows -> {out}")
