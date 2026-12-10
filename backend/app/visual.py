"""Visual page retrieval, for the eval: a page is searched as a picture, with no text extraction.

A late-interaction model (ColQwen2) turns a page image into a few hundred vectors and a question into one vector per
token. A page's score is the sum, over the question's vectors, of each one's best match among the page's vectors
("MaxSim"). What it finds is a whole page, so compare it with the text retrievers page by page (`--unit page`).

Only the eval uses this. It needs the "visual" extra and, in practice, a GPU; the reader itself searches text.
"""
import hashlib
import io
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import numpy as np
import pymupdf

from .chunks import Chunk
from .config import settings
from .retrieval import DEFAULT_K, Hit

log = logging.getLogger(__name__)

# The model cuts a page into at most 768 patches of 28 x 28 pixels, about 0.6 megapixels. A letter page at this
# resolution is about 1.4 megapixels, so the model always has more than it keeps and small print stays sharp.
RENDER_DPI = 120
PAGE_BATCH = 1   # pages per model call: one page already fills most of a 6 GB graphics card


class PageEncoder(Protocol):
    name: str   # of the model; part of the cache key

    def embed_pages(self, images: list[bytes]) -> list[np.ndarray]: ...   # PNG pictures -> (vectors, dim) each

    def embed_query(self, text: str) -> np.ndarray: ...                   # -> (tokens, dim)


def render_pages(pdf: Path, dpi: int = RENDER_DPI) -> Iterator[tuple[bytes, float, float]]:
    """Each page as (PNG picture, page width, page height), the size in PDF points as the page is shown."""
    with pymupdf.open(pdf) as doc:
        for page in doc:
            yield page.get_pixmap(dpi=dpi, alpha=False).tobytes("png"), page.rect.width, page.rect.height


class PageIndex:
    """One PDF's pages, each as the vectors of its picture. A hit is a whole page: a chunk with no text whose one
    rectangle is the page.

    In a library-wide search the reader orders PDFs by how many of the question's words the best hit's text holds, then
    by its score (retrieval.document_order). A page hit has no text, so PDFs are ordered by their best page's score
    alone. That is sound here: MaxSim scores come from one model and are not rescaled per PDF."""

    def __init__(self, vectors: list[np.ndarray], sizes: list[tuple[float, float]], encoder: PageEncoder):
        if len(vectors) != len(sizes):
            raise ValueError(f"{len(vectors)} pages of vectors for {len(sizes)} page sizes")
        for n, v in enumerate(vectors, start=1):
            if np.ndim(v) != 2:
                raise ValueError(f"page {n}: expected a table of vectors, got {np.ndim(v)} dimension(s)")
            if len(v) == 0:
                raise ValueError(f"page {n} has no vectors")
        self.chunks = [Chunk(f"page-{n}", n, "", [[n, 0.0, 0.0, float(w), float(h)]])
                       for n, (w, h) in enumerate(sizes, start=1)]
        self.embeddings = np.concatenate(vectors).astype(np.float32) if vectors else None
        self._starts = np.cumsum([0, *(len(v) for v in vectors[:-1])]) if vectors else np.zeros(0, dtype=int)
        self.encoder = encoder

    def scores(self, query: str) -> np.ndarray:
        """Each page's MaxSim score for the question."""
        q = np.asarray(self.encoder.embed_query(query), dtype=np.float32)
        best = np.maximum.reduceat(q @ self.embeddings.T, self._starts, axis=1)   # (question vectors, pages)
        return best.sum(axis=0)

    def search(self, query: str, k: int = DEFAULT_K) -> list[Hit]:
        """The k best pages, best first."""
        if not self.chunks or not query.strip() or k < 1:
            return []
        s = self.scores(query)
        return [Hit(self.chunks[i], float(s[i])) for i in np.argsort(-s, kind="stable")[:k]]

    def save(self, path: Path) -> None:
        sizes = np.array([c.rects[0][3:5] for c in self.chunks], dtype=np.float64).reshape(-1, 2)
        vectors = self.embeddings if self.embeddings is not None else np.zeros((0, 0), dtype=np.float32)
        with path.open("wb") as f:   # a handle, so numpy does not add ".npz" to a name that lacks it
            np.savez(f, vectors=vectors, starts=self._starts, sizes=sizes)

    @classmethod
    def load(cls, path: Path, encoder: PageEncoder) -> "PageIndex":
        with np.load(path) as saved:
            vectors, starts, sizes = saved["vectors"], saved["starts"], saved["sizes"]
        pages = np.split(vectors, starts[1:]) if len(starts) else []
        return cls(pages, [(w, h) for w, h in sizes], encoder)


def _cache_file(cache: Path, pdf: Path, encoder: PageEncoder) -> Path:
    digest = hashlib.sha256(pdf.read_bytes())
    digest.update(f"|{encoder.name}|{RENDER_DPI}".encode())
    return cache / f"{pdf.stem}.{digest.hexdigest()[:16]}.npz"


def build_page_index(pdf: Path, encoder: PageEncoder, cache: Path | None = None) -> PageIndex:
    """The page index of one PDF. With `cache` (a folder), the vectors are saved there and a later call for the same
    file contents, model and resolution reads them back; embedding a page takes seconds even on a GPU."""
    saved = _cache_file(cache, pdf, encoder) if cache is not None else None
    if saved is not None and saved.is_file():
        return PageIndex.load(saved, encoder)
    vectors: list[np.ndarray] = []
    sizes: list[tuple[float, float]] = []
    batch: list[bytes] = []
    for png, width, height in render_pages(pdf):
        sizes.append((width, height))
        batch.append(png)
        if len(batch) == PAGE_BATCH:
            vectors.extend(encoder.embed_pages(batch))
            batch = []
    if batch:
        vectors.extend(encoder.embed_pages(batch))
    index = PageIndex(vectors, sizes, encoder)
    if saved is not None:
        saved.parent.mkdir(parents=True, exist_ok=True)
        index.save(saved)
    return index


class ColQwenEncoder:
    def __init__(self, model_name: str, four_bit: bool = False):
        import torch  # heavy imports: only when actually used
        from sentence_transformers import MultiVectorEncoder
        self.name = model_name + ("@4bit" if four_bit else "")
        model_kwargs: dict = {"torch_dtype": torch.bfloat16}
        if four_bit:   # about a third of the graphics memory, for cards the full model does not fit on
            from transformers import BitsAndBytesConfig
            # the model reads its output layer's weight type to cast what it feeds it, so that layer stays as it is
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["embedding_proj_layer"])
        self.model = MultiVectorEncoder(model_name, model_kwargs=model_kwargs)

    def embed_pages(self, images: list[bytes]) -> list[np.ndarray]:
        from PIL import Image
        pictures = [Image.open(io.BytesIO(png)).convert("RGB") for png in images]
        vectors = self.model.encode_document(pictures, batch_size=PAGE_BATCH, convert_to_numpy=True,
                                             show_progress_bar=False)
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self.model.encode_query(text, convert_to_numpy=True, show_progress_bar=False),
                          dtype=np.float32)


_loaded: PageEncoder | None = None
_failed = False
_lock = threading.Lock()


def get_page_encoder() -> PageEncoder | None:
    """The shared page encoder (VISUAL_MODEL), loaded on first use; None when it cannot be loaded."""
    global _loaded, _failed
    with _lock:
        if _failed:
            return None
        if _loaded is None:
            try:
                _loaded = ColQwenEncoder(settings.visual_model, settings.visual_4bit)
            except ImportError as e:
                log.info("the visual extra is not installed (%s): no page encoder", e)
                _failed = True
            except Exception as e:  # noqa: BLE001 - e.g. the model cannot be downloaded, or does not fit in memory
                log.warning("could not load %s (%s): no page encoder", settings.visual_model, e)
                _failed = True
        return _loaded
