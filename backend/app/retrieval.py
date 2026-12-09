"""Hybrid search over chunks: BM25 (scaled by the best raw score) blended with cosine similarity.

Falls back to BM25 alone when there are no embeddings or no embedder is loaded, and when embedding a query fails.
`Index.reranked` adds a second stage: a cross-encoder re-scores the first stage's top candidates.
"""
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Plus

from .chunks import Chunk

DEFAULT_K = 8
K_PER_DOC = 3   # hits kept per document in a library-wide search
MAX_DOCS = 10   # documents kept in a library-wide search
W_EMBED, W_BM25 = 0.6, 0.4

log = logging.getLogger(__name__)
_WORD = re.compile(r"\w+", re.UNICODE)


# English function words. They still count towards BM25 (where idf already discounts them), but a chunk sharing only
# these with the query is not a keyword match, and they are not marked or counted as covered query terms.
STOPWORDS = frozenset("""
a about after all also am an and any are as at be been before being but by can could did do does doing for from had
has have having he her here hers him his how i if in into is it its just me more most my no nor not of off on once only
or other our ours out over own same she should so some such than that the their theirs them then there these they
this those through to too under until up very was we were what when where which while who whom why will with would you
your yours
""".split())


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def match_terms(query: str) -> set[str]:
    """The query words a chunk must share to be a keyword match: its non-stopwords, or all of them if that is none."""
    words = set(tokenize(query))
    return (words - STOPWORDS) or words


class Embedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> np.ndarray: ...


@dataclass
class Hit:
    chunk: Chunk
    score: float


def document_order(query: str) -> Callable[[list[Hit]], tuple[float, float]]:
    """Sort key for a library-wide search: give it a document's hits, best first; the larger key is the better document.

    The key is the best hit's query-term coverage (the fraction of the query's match terms, its non-stopwords, in its
    text), then its score. Scores alone cannot rank documents: they are in [0, 1] in both hybrid and BM25-only mode but
    are normalised per document, so not calibrated across documents.
    """
    terms = match_terms(query)

    def key(hits: list[Hit]) -> tuple[float, float]:
        best = hits[0]
        coverage = len(terms & set(tokenize(best.chunk.text))) / len(terms) if terms else 0.0
        return coverage, best.score
    return key


class Index:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None, embedder: Embedder | None = None,
                 texts: list[str] | None = None):
        """`texts[i]` is what is searched for `chunks[i]`: the chunk's own text unless given, which lets a title or a
        section name be searchable without being part of the chunk. `embeddings` are of those texts."""
        self.chunks = chunks
        self.texts = [c.text for c in chunks] if texts is None else texts
        if len(self.texts) != len(chunks):
            raise ValueError(f"{len(self.texts)} search texts for {len(chunks)} chunks")
        usable = embeddings is not None and embedder is not None and len(embeddings) == len(chunks)
        self.embeddings = embeddings if usable else None
        self.embedder = embedder if usable else None
        # BM25Plus rather than Okapi: Okapi's idf is 0 for a term in half the chunks, so a short document (a few
        # chunks) would score its own words 0 and never match.
        tokens = [tokenize(t) for t in self.texts]
        self._words = [set(t) for t in tokens]
        self._bm25 = BM25Plus(tokens) if chunks else None

    @property
    def mode(self) -> str:
        return "hybrid" if self.embeddings is not None else "bm25"

    def scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        terms = tokenize(query)
        bm = np.asarray(self._bm25.get_scores(terms), dtype=float) if self._bm25 and terms else np.zeros(n)
        hi = bm.max() if n else 0.0
        bm_norm = bm / hi if hi > 0 else np.zeros(n)
        if self.mode == "bm25" or not query.strip():
            return bm_norm
        try:
            q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        except Exception as e:  # noqa: BLE001 - e.g. the model fails at query time: stay usable with BM25 alone
            log.warning("embedding the query failed (%s): BM25-only search", type(e).__name__)
            self.embeddings = self.embedder = None
            return bm_norm
        cos = self.embeddings @ (q / (np.linalg.norm(q) or 1.0))
        return W_EMBED * cos + W_BM25 * bm_norm

    def _top(self, query: str, k: int, allow: Sequence[bool] | None) -> list[tuple[int, float]]:
        """(position, score) of the best k chunks among those that may be returned, best first."""
        if not self.chunks or not query.strip() or k < 1:
            return []
        s = self.scores(query)
        keep = np.ones(len(self.chunks), dtype=bool) if allow is None else np.asarray(allow, dtype=bool)
        if self.mode == "bm25":
            # BM25Plus gives absent terms a constant positive score, so a score says nothing about a match
            terms = match_terms(query)
            keep = keep & np.fromiter((bool(w & terms) for w in self._words), dtype=bool, count=len(self._words))
        order = np.argsort(-s, kind="stable")
        return [(int(i), float(s[i])) for i in order[keep[order]][:k]]

    def search(self, query: str, k: int = DEFAULT_K, allow: Sequence[bool] | None = None) -> list[Hit]:
        """Top-k chunks, best first. BM25-only search returns only chunks that contain a query word (see match_terms).

        `allow[i]` says whether `chunks[i]` may be returned (one document of several, the pages read so far); the
        filter comes before the cut to k, so the result is the best k of the allowed chunks.
        """
        return [Hit(self.chunks[i], score) for i, score in self._top(query, k, allow)]

    def reranked(self, query: str, k: int, reranker: Reranker, depth: int,
                 allow: Sequence[bool] | None = None) -> list[Hit]:
        """The first `depth` hits of `search`, reordered by the reranker's score of their search text; a hit's score
        becomes that score. The reranker only sees hits, so a chunk the search leaves out never comes back. If it
        fails, the search's own order stands."""
        top = self._top(query, max(k, depth), allow)
        if not top:
            return []
        try:
            scores = np.asarray(reranker.score(query, [self.texts[i] for i, _ in top]), dtype=float)
        except Exception as e:  # noqa: BLE001 - stay usable with the first-stage order
            log.warning("reranking failed (%s): first-stage order kept", type(e).__name__)
            return [Hit(self.chunks[i], score) for i, score in top[:k]]
        return [Hit(self.chunks[top[j][0]], float(scores[j])) for j in np.argsort(-scores, kind="stable")[:k]]
