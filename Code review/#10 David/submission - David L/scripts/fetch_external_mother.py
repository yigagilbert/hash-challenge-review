"""Download the MOTHER maternal-health QA dataset (external data, documented
for competition reproducibility / rules compliance).

Source : Harvard Dataverse, "MOTHER: A Dataset For Maternal Online Technology
         for Health Care Dataset"
DOI    : 10.7910/DVN/EZLCH3
File   : mother_question_and_answer_pairs_data.json (datafile id 10775403)
License: CC0 1.0 (public domain) — verified via the Dataverse metadata API
Content: 501 English {question, answer} maternal-health QA pairs.

Usage:
  python fetch_external_mother.py
Writes: solution/data_external/MOTHER/mother_qa_pairs.json
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
DST = DATA / "solution" / "data_external" / "MOTHER"
URL = "https://dataverse.harvard.edu/api/access/datafile/10775403"
UA = {"User-Agent": "Mozilla/5.0 (zindi-mhqa research data fetch)"}


def main():
    DST.mkdir(parents=True, exist_ok=True)
    out = DST / "mother_qa_pairs.json"
    req = urllib.request.Request(URL, headers=UA)
    raw = urllib.request.urlopen(req, timeout=60).read()
    out.write_bytes(raw)
    data = json.loads(raw)
    assert isinstance(data, list) and data and set(data[0]) >= {"question", "answer"}, "unexpected schema"
    print(f"wrote {out}: {len(data)} QA pairs ({len(raw)} bytes), license CC0 1.0, DOI 10.7910/DVN/EZLCH3")


if __name__ == "__main__":
    main()
