"""AfriE5 retrieval helpers wrapped in OOP form."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(slots=True)
class EncodedCorpus:
    ids: list[str]
    matrix: np.ndarray  # L2-normalised, shape (n, d), dtype float32


class AfriE5Encoder:
    """Light wrapper around sentence-transformers AfriE5-Large-instruct.

    Loads lazily so importing this module does not pull torch.
    """

    def __init__(
        self,
        model_id: str = "McGill-NLP/AfriE5-Large-instruct",
        device: str = "cuda",
        batch_size: int = 128,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._batch_size = batch_size
        self._model = None  # populated on first use

    def _ensure_loaded(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # local import

            self._model = SentenceTransformer(self._model_id, device=self._device)

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        vecs = self._model.encode(
            list(sentences),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vecs.astype("float32", copy=False)

    def encode_corpus(self, ids: Iterable[str], sentences: Sequence[str]) -> EncodedCorpus:
        ids_list = list(ids)
        if len(ids_list) != len(sentences):
            raise ValueError("ids/sentences length mismatch")
        return EncodedCorpus(ids=ids_list, matrix=self.encode(sentences))


class TopKSelector:
    """Cosine top-k against a pre-encoded corpus, with same-subset masking."""

    def __init__(self, corpus: EncodedCorpus, subsets: Sequence[str]) -> None:
        if len(subsets) != len(corpus.ids):
            raise ValueError("subset list must align with corpus.ids")
        self._corpus = corpus
        self._subsets = np.array(subsets)

    def pick(self, query_vecs: np.ndarray, k: int, query_subsets: Sequence[str]) -> list[list[int]]:
        sims = query_vecs @ self._corpus.matrix.T  # (q, n)
        picks: list[list[int]] = []
        for i, qs in enumerate(query_subsets):
            mask = self._subsets == qs
            if not mask.any():
                mask = np.ones_like(self._subsets, dtype=bool)
            scores = np.where(mask, sims[i], -np.inf)
            top = np.argpartition(-scores, kth=min(k, scores.size - 1))[:k]
            top = top[np.argsort(-scores[top])]
            picks.append([int(j) for j in top])
        return picks
