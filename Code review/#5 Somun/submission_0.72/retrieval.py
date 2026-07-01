"""AfriE5 dense retrieval of RAG exemplars.

Scope policy:
  * train  -> retrieve from train, excluding the query row itself
  * val    -> retrieve from train
  * test   -> retrieve from train + val

Encoder is McGill-NLP/AfriE5-Large-instruct. Retrieval is global (cross-subset)
by default — semantic similarity from the multilingual encoder; pass
``same_subset=True`` to restrict to the query's subset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class Corpus:
    ids: list[str]
    questions: list[str]
    answers: list[str]
    subsets: list[str]
    vecs: np.ndarray | None = None        # (n, d) L2-normalised


class AfriE5Encoder:
    """Lazy wrapper over AfriE5-Large-instruct (importing this module is cheap)."""

    def __init__(self, model_id: str = "McGill-NLP/AfriE5-Large-instruct",
                 device: str = "cuda", batch_size: int = 128) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._st = None

    def _load(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.model_id, device=self.device)

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        v = self._st.encode(texts, batch_size=self.batch_size,
                            normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)
        return v.astype("float32", copy=False)

    def build_corpus(self, ids, questions, answers, subsets) -> Corpus:
        c = Corpus(list(ids), list(questions), list(answers), list(subsets))
        c.vecs = self.encode(c.questions)
        return c

    def retrieve(self, q_ids, q_questions, q_subsets, corpus: Corpus, k: int,
                 same_subset: bool = False) -> list[list[int]]:
        """Per query, return indices into ``corpus`` of the top-k exemplars."""
        assert corpus.vecs is not None
        sims = self.encode(q_questions) @ corpus.vecs.T
        c_sub = np.asarray(corpus.subsets)
        c_ids = np.asarray(corpus.ids)
        out: list[list[int]] = []
        for r, (qid, qs) in enumerate(zip(q_ids, q_subsets)):
            row = sims[r].copy()
            row[c_ids == qid] = -np.inf                  # self-exclusion
            if same_subset:
                m = c_sub == qs
                if m.any():
                    row[~m] = -np.inf
            kk = min(k, int(np.isfinite(row).sum()))
            top = np.argpartition(-row, kth=kk - 1)[:kk]
            out.append([int(j) for j in top[np.argsort(-row[top])]])
        return out
