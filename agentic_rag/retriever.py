"""Chunking and hybrid search: BM25 keywords + MiniLM vectors, merged with RRF."""
import hashlib
import logging
import re
from dataclasses import dataclass

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Plus

from .loaders import Page

log = logging.getLogger(__name__)
RRF_K = 60  # standard constant from the Reciprocal Rank Fusion paper

STOPWORDS = set(
    "a an and are as at be been but by can could did do does for from give had has have how i if in "
    "into is it its let me my not of on or our please should so some such tell than that the their "
    "them then there these they this to us was we were what when where which who why will with would "
    "you your about say says mention explain describe define".split()
)


def stem(word: str) -> str:
    """Tiny suffix stripper so that "trees" matches "tree"."""
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    location: str

    @property
    def citation(self) -> str:
        return f"{self.source}, {self.location}" if self.location else self.source


def split_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks: dict[str, Chunk] = {}
    for page in pages:
        for text in splitter.split_text(page.text):
            # The ID comes from the content, so indexing a file twice adds nothing.
            key = f"{page.source}|{page.location}|{text}"
            chunk_id = hashlib.sha1(key.encode()).hexdigest()[:12]
            chunks[chunk_id] = Chunk(chunk_id, text, page.source, page.location)
    return list(chunks.values())


class MiniLMEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class Reranker:
    """A cross-encoder reads the question and a chunk together. Slower than search, but more precise."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.predict([(query, text) for text in texts]))


def load_reranker(model_name: str):
    """Return the reranker, or None if it is switched off or can't be loaded."""
    if not model_name:
        return None
    try:
        return Reranker(model_name)
    except Exception as exc:
        log.warning("Reranker unavailable, using search order: %s", exc)
        return None


def load_embedder(model_name: str):
    """Return the embedder, or None (keyword search only) if it can't be loaded."""
    try:
        return MiniLMEmbedder(model_name)
    except Exception as exc:
        log.warning("Embedding model unavailable, using keyword search only: %s", exc)
        return None


class HybridRetriever:
    def __init__(self, embedder=None, candidates: int = 20, reranker=None):
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.chunks: list[Chunk] = []
        self.bm25 = None
        self.index = None

    @property
    def mode(self) -> str:
        return ("hybrid" if self.embedder else "keyword") + (" + reranker" if self.reranker else "")

    def add(self, chunks: list[Chunk]) -> int:
        """Index new chunks and return how many were actually new."""
        known = {c.id for c in self.chunks}
        new = [c for c in chunks if c.id not in known]
        if not new:
            return 0
        if self.embedder:
            import faiss

            vectors = np.asarray(self.embedder([c.text for c in new]), dtype="float32")
            if self.index is None:
                # Inner product on normalised vectors is cosine similarity.
                self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        self.chunks += new
        self.bm25 = BM25Plus([tokenize(c.text) or ["_"] for c in self.chunks])
        return len(new)

    def _keyword_ranking(self, query: str) -> list[int]:
        terms = set(tokenize(query))
        scores = self.bm25.get_scores(list(terms))
        order = np.argsort(-scores, kind="stable")
        # BM25Plus gives every chunk a base score, so keep only real word matches.
        matches = [int(i) for i in order if terms & set(tokenize(self.chunks[i].text))]
        return matches

    def _vector_ranking(self, query: str) -> list[int]:
        if self.index is None:
            return []
        vector = np.asarray(self.embedder([query]), dtype="float32")
        _, ids = self.index.search(vector, len(self.chunks))
        return [int(i) for i in ids[0] if i >= 0]

    def search(self, query: str, k: int = 4, mode: str = "best", sources: list[str] | None = None) -> list[Chunk]:
        """Find the k best chunks, optionally only in some files.

        mode is best (hybrid, then reranked), hybrid, keyword or vector. The last three exist
        for the evaluation.
        """
        if not self.chunks:
            return []
        rankings = []
        if mode in ("best", "hybrid", "keyword"):
            rankings.append(self._keyword_ranking(query))
        if mode in ("best", "hybrid", "vector"):
            rankings.append(self._vector_ranking(query))
        scores: dict[int, float] = {}
        for ranking in rankings:
            if sources:
                ranking = [i for i in ranking if self.chunks[i].source in sources]
            ranking = ranking[: self.candidates]
            for rank, i in enumerate(ranking, start=1):
                scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(scores, key=scores.get, reverse=True)
        if mode == "best" and self.reranker and best:
            best = best[: self.candidates]
            rerank = dict(zip(best, self.reranker(query, [self.chunks[i].text for i in best])))
            best.sort(key=rerank.get, reverse=True)
        best = best[:k]
        return [self.chunks[i] for i in best]
