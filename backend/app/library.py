"""The document library on disk: one folder per PDF, named by a hash of its bytes (so re-uploading is a no-op).

data/docs/<id>/doc.pdf, meta.json, chunks.json and, when an embedder is available, embeddings.npy. A document added
while there was no embedder gets its embeddings the first time its index is loaded by a library that has one.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .chunks import Chunk, make_chunks
from .config import settings
from .pdftext import PageSize, extract, title_of
from .retrieval import DEFAULT_K, Embedder, Hit, Index, Reranker, match_terms, tokenize

log = logging.getLogger(__name__)
DOC_ID = re.compile(r"^[0-9a-f]{16}$")
# What a document's folder holds. A folder written by an older version is rebuilt from its doc.pdf the first time its
# index is loaded, because the chunks themselves differ:
#   2  line boxes in the displayed page (version 1 had them in the unrotated page)
#   3  columns read one after the other, ligatures spelled out (see pdftext)
INDEX_VERSION = 3


class NoTextLayer(ValueError):
    """The PDF has no extractable text (a scan); OCR is not supported yet."""


@dataclass
class DocMeta:
    id: str
    title: str
    filename: str
    pages: int
    chunks: int
    page_sizes: list[list[float]]   # [width, height] per page, in points
    embedded: bool
    added: float
    index_version: int = 1          # absent from meta.json files written before version 2

    def to_json(self) -> dict:
        return asdict(self)


def doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _write(folder: Path, meta: DocMeta, chunks: list[Chunk], embeddings: np.ndarray | None) -> None:
    """The index files of one document. meta.json goes last and in one step: it carries the version, so a folder that
    was only half written still counts as old."""
    (folder / "chunks.json").write_text(json.dumps([c.to_json() for c in chunks]), encoding="utf-8")
    if embeddings is not None:
        np.save(folder / "embeddings.npy", embeddings)
    else:
        (folder / "embeddings.npy").unlink(missing_ok=True)
    (folder / "meta.json.tmp").write_text(json.dumps(meta.to_json()), encoding="utf-8")
    os.replace(folder / "meta.json.tmp", folder / "meta.json")


class Library:
    def __init__(self, root: Path, embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.root = root
        self.embedder = embedder
        self.reranker = reranker
        self._indexes: dict[str, Index] = {}
        self._add_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _dir(self, id_: str) -> Path:
        if not DOC_ID.match(id_):
            raise KeyError(id_)
        return self.root / id_

    def list(self) -> list[DocMeta]:
        if not self.root.is_dir():
            return []
        metas = []
        for d in self.root.iterdir():
            path = d / "meta.json"
            if DOC_ID.match(d.name) and path.is_file():
                metas.append(DocMeta(**json.loads(path.read_text(encoding="utf-8"))))
        return sorted(metas, key=lambda m: m.added, reverse=True)

    def get(self, id_: str) -> DocMeta:
        path = self._dir(id_) / "meta.json"
        if not path.is_file():
            raise KeyError(id_)
        return DocMeta(**json.loads(path.read_text(encoding="utf-8")))

    def pdf_path(self, id_: str) -> Path:
        path = self._dir(id_) / "doc.pdf"
        if not path.is_file():
            raise KeyError(id_)
        return path

    def _add_lock(self, id_: str) -> threading.Lock:
        with self._locks_guard:
            return self._add_locks.setdefault(id_, threading.Lock())

    def add(self, data: bytes, filename: str) -> DocMeta:
        """Extract, chunk, embed and save a PDF; returns the existing entry if the same bytes were added before."""
        id_ = doc_id(data)
        with self._add_lock(id_):  # concurrent uploads of the same bytes do the work once
            try:
                return self.get(id_)
            except KeyError:
                pass
            return self._add(id_, data, filename)

    def _build(self, data: bytes) -> "tuple[list[Chunk], np.ndarray | None, list[PageSize]]":
        """Extract, chunk and (with an embedder) embed a PDF."""
        blocks, sizes = extract(data)
        chunks = make_chunks(blocks)
        if not chunks:
            raise NoTextLayer("no text layer found (a scanned PDF?); OCR is not supported yet")
        embeddings = None
        if self.embedder is not None:
            embeddings = np.asarray(self.embedder.embed_passages([c.text for c in chunks]), dtype=np.float32)
        return chunks, embeddings, sizes

    def _add(self, id_: str, data: bytes, filename: str) -> DocMeta:
        chunks, embeddings, sizes = self._build(data)
        stem = Path(filename).stem or "Untitled"
        meta = DocMeta(id=id_, title=title_of(data, stem), filename=Path(filename).name, pages=len(sizes),
                       chunks=len(chunks), page_sizes=[[s.width, s.height] for s in sizes],
                       embedded=embeddings is not None, added=time.time(), index_version=INDEX_VERSION)
        # write into a temp folder and rename, so a crash never leaves a half-written doc that list() would show
        final = self._dir(id_)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".tmp-"))
        try:
            (tmp / "doc.pdf").write_bytes(data)
            _write(tmp, meta, chunks, embeddings)
            try:
                os.replace(tmp, final)
            except OSError:  # another process finished the same PDF first
                if not (final / "meta.json").is_file():
                    raise
                return self.get(id_)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return meta

    def _rebuild(self, id_: str) -> None:
        """Index a stored PDF again, in place, when its folder was written by an older INDEX_VERSION."""
        with self._add_lock(id_):
            meta = self.get(id_)
            if meta.index_version >= INDEX_VERSION:  # another thread got here first
                return
            folder = self._dir(id_)
            chunks, embeddings, sizes = self._build((folder / "doc.pdf").read_bytes())
            meta = replace(meta, pages=len(sizes), chunks=len(chunks), page_sizes=[[s.width, s.height] for s in sizes],
                           embedded=embeddings is not None, index_version=INDEX_VERSION)
            _write(folder, meta, chunks, embeddings)

    def _embed_stored(self, id_: str) -> None:
        """Embed a stored document that has no embeddings: it was added while the library had no embedder (or its
        embeddings file is gone). Its chunks stay as they are. If embedding fails it keeps keyword search, and a later
        load tries again."""
        with self._add_lock(id_):
            folder = self._dir(id_)
            meta = self.get(id_)
            if meta.embedded and (folder / "embeddings.npy").is_file():  # another thread got here first
                return
            chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
            try:
                embeddings = np.asarray(self.embedder.embed_passages([c.text for c in chunks]), dtype=np.float32)
            except Exception as e:  # e.g. out of memory: stay usable with BM25 alone
                log.warning("embedding %s failed (%s): keyword search only for now", id_, type(e).__name__)
                return
            _write(folder, replace(meta, embedded=True), chunks, embeddings)

    def delete(self, id_: str) -> None:
        d = self._dir(id_)
        if not d.is_dir():
            raise KeyError(id_)
        self._indexes.pop(id_, None)
        shutil.rmtree(d)

    def index(self, id_: str) -> Index:
        if id_ not in self._indexes:
            d = self._dir(id_)
            if not (d / "chunks.json").is_file():
                raise KeyError(id_)
            if self.get(id_).index_version < INDEX_VERSION:
                self._rebuild(id_)
            emb_path = d / "embeddings.npy"
            if self.embedder is not None and not (self.get(id_).embedded and emb_path.is_file()):
                self._embed_stored(id_)
            chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
            emb = np.load(emb_path) if emb_path.is_file() else None
            self._indexes[id_] = Index(chunks, emb, self.embedder)
        return self._indexes[id_]

    def search(self, id_: str, query: str, k: int = DEFAULT_K) -> "list[Hit]":
        """One document's top hits, reranked (from the first RERANK_DEPTH) when the library has a reranker."""
        index = self.index(id_)
        if self.reranker is None:
            return index.search(query, k)
        return index.reranked(query, k, self.reranker, settings.rerank_depth)

    def search_all(self, query: str, k_per_doc: int = 3, max_docs: int = 10) -> "list[tuple[DocMeta, list[Hit], str]]":
        """Search every document; keep each one's top hits, drop those with none, best document first.

        Each group is (document, hits, mode of its index). Documents are ordered by the best hit's query-term coverage
        (the fraction of the query's match terms, its non-stopwords, in its text), then by its score. Scores alone cannot
        rank documents: they are in [0, 1] in both hybrid and BM25-only mode but are normalised per document, so not
        calibrated across documents.

        With a reranker, each document reranks its own candidates. A cross-encoder scores each (query, passage) pair on
        its own, so these scores are the same as reranking the merged list would give, and the tie-break compares like
        with like.
        """
        terms = match_terms(query)

        def coverage(hit: Hit) -> float:
            return len(terms & set(tokenize(hit.chunk.text))) / len(terms) if terms else 0.0

        groups = []
        for meta in self.list():
            try:
                hits = self.search(meta.id, query, k_per_doc)
                mode = self.index(meta.id).mode  # after the search: a query that cannot be embedded turns it to bm25
            except KeyError:  # deleted since list()
                continue
            if hits:
                groups.append((meta, hits, mode))
        groups.sort(key=lambda g: (coverage(g[1][0]), g[1][0].score), reverse=True)
        return groups[:max_docs]
