"""Память фактов: короткие факты, гибридный поиск (эмбеддинги + BM25, слияние RRF)."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Protocol

import numpy as np
from rank_bm25 import BM25Plus

from tgbot.config import Settings
from tgbot.models import Fact
from tgbot.storage import Store

Kind = Literal["passage", "query"]
K_RRF = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _normalize(v: np.ndarray) -> list[float]:
    n = float(np.linalg.norm(v))
    return (v / n).tolist() if n > 0 else v.tolist()


class Embedder(Protocol):
    def embed(self, texts: list[str], kind: Kind = "passage") -> list[list[float]]:
        """Нормированные векторы. kind различает запрос и документ (нужно e5)."""
        ...


class HashEmbedder:
    """Детерминированный эмбеддер без модели: хэш-мешок символьных 3-грамм. Для тестов и отладки."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float64)
        s = f" {' '.join(tokenize(text))} "
        for i in range(len(s) - 2):
            h = hashlib.md5(s[i : i + 3].encode()).digest()
            v[int.from_bytes(h[:4], "little") % self.dim] += 1.0
        return _normalize(v)

    def embed(self, texts: list[str], kind: Kind = "passage") -> list[list[float]]:
        return [self._one(t) for t in texts]


class LocalEmbedder:
    """sentence-transformers, импорт и загрузка модели лениво при первом вызове."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._e5 = "e5" in model_name.lower()

    def embed(self, texts: list[str], kind: Kind = "passage") -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        if self._e5:
            texts = [f"{kind}: {t}" for t in texts]
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


def make_embedder(settings: Settings) -> Embedder:
    if settings.embeddings == "hash":
        return HashEmbedder()
    return LocalEmbedder(settings.embeddings_model)


def _rrf(rankings: list[list[int]], k_rrf: int = K_RRF) -> list[int]:
    """Reciprocal Rank Fusion: индексы, отсортированные по сумме 1/(k + ранг)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def bm25_ranking(query: str, texts: list[str]) -> list[int]:
    """Индексы текстов, где есть хотя бы одно слово запроса, по убыванию BM25."""
    q = tokenize(query)
    docs = [tokenize(t) for t in texts]
    if not q or not any(docs):
        return []
    # BM25Plus: idf всегда положительный, в отличие от Okapi на маленьком корпусе
    scores = BM25Plus(docs).get_scores(q)
    qset = set(q)
    hits = [i for i, d in enumerate(docs) if qset & set(d)]
    return sorted(hits, key=lambda i: (-scores[i], i))


class LongTermMemory:
    def __init__(self, store: Store, embedder: Embedder, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def search(self, query: str, k: int | None = None) -> list[Fact]:
        """Гибридный поиск: косинус + BM25, слияние RRF, топ-k."""
        k = self.settings.search_k if k is None else k
        items = self.store.all_facts()
        if not items or k <= 0:
            return []
        facts = [f for f, _ in items]
        matrix = np.array([e for _, e in items], dtype=np.float64)
        qv = np.array(self.embedder.embed([query], kind="query")[0], dtype=np.float64)
        cos = matrix @ qv
        vec_rank = sorted(range(len(facts)), key=lambda i: (-cos[i], i))
        text_rank = bm25_ranking(query, [f.text for f in facts])
        return [facts[i] for i in _rrf([vec_rank, text_rank])[:k]]

    def search_scored(self, query: str, k: int | None = None) -> list[tuple[Fact, float]]:
        """То же, что search (порядок гибридный, как у бота), плюс косинусная близость каждого факта к запросу."""
        k = self.settings.search_k if k is None else k
        items = self.store.all_facts()
        if not items or k <= 0:
            return []
        facts = [f for f, _ in items]
        matrix = np.array([e for _, e in items], dtype=np.float64)
        qv = np.array(self.embedder.embed([query], kind="query")[0], dtype=np.float64)
        cos = matrix @ qv
        vec_rank = sorted(range(len(facts)), key=lambda i: (-cos[i], i))
        text_rank = bm25_ranking(query, [f.text for f in facts])
        return [(facts[i], float(cos[i])) for i in _rrf([vec_rank, text_rank])[:k]]

    def add(self, text: str) -> tuple[Fact, Fact | None]:
        """Добавляет факт. Второй элемент — самый похожий старый факт, если косинус ≥ порога (дубль)."""
        emb = self.embedder.embed([text], kind="passage")[0]
        dup = None
        items = self.store.all_facts()
        if items:
            cos = np.array([e for _, e in items], dtype=np.float64) @ np.array(emb, dtype=np.float64)
            best = int(np.argmax(cos))
            if cos[best] >= self.settings.duplicate_threshold:
                dup = items[best][0]
        return self.store.add_fact(text, emb), dup

    def upsert(self, text: str) -> tuple[Fact, Fact | None]:
        """Добавляет факт, а если очень похожий уже есть (косинус ≥ порога), заменяет его текст.
        Второй элемент — прежняя версия заменённого факта или None."""
        emb = self.embedder.embed([text], kind="passage")[0]
        items = self.store.all_facts()
        if items:
            cos = np.array([e for _, e in items], dtype=np.float64) @ np.array(emb, dtype=np.float64)
            best = int(np.argmax(cos))
            if cos[best] >= self.settings.duplicate_threshold:
                old = items[best][0]
                if old.text == text:  # такой факт уже есть: ничего не меняем
                    return old, old
                return self.store.update_fact(old.id, text, emb), old
        return self.store.add_fact(text, emb), None

    def update(self, id: str, text: str) -> Fact | None:
        emb = self.embedder.embed([text], kind="passage")[0]
        return self.store.update_fact(id, text, emb)

    def delete(self, id: str) -> bool:
        return self.store.delete_fact(id)

    def get(self, id: str) -> Fact | None:
        return self.store.get_fact(id)
