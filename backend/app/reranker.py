"""Cross-encoder scores for (query, passage) pairs, to rerank the first-stage candidates. Opt-in (RERANK=auto) and
imported lazily, like the embedder; search skips the rerank stage if it is unavailable."""
import logging
import threading

import numpy as np

from .config import settings

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # heavy import: only when actually used
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # one output label, so predict() applies a sigmoid: relevance in (0, 1), independent of the other passages
        return np.asarray(self.model.predict([(query, t) for t in texts], batch_size=batch_size), dtype=float)


_loaded: CrossEncoderReranker | None = None
_failed = False
_lock = threading.Lock()


def get_reranker(force: bool = False) -> CrossEncoderReranker | None:
    """The shared reranker (RERANK_MODEL) when RERANK=auto, or when forced, loaded on first use; None when reranking
    is off or the model cannot be loaded."""
    global _loaded, _failed
    if settings.rerank == "off" and not force:
        return None
    with _lock:
        if _failed:
            return None
        if _loaded is None:
            try:
                _loaded = CrossEncoderReranker(settings.rerank_model)
            except ImportError:
                log.info("sentence-transformers not installed (uv sync --extra embed): no reranking")
                _failed = True
            except Exception as e:  # noqa: BLE001 - e.g. the model cannot be downloaded offline
                log.warning("could not load %s (%s): no reranking", settings.rerank_model, e)
                _failed = True
        return _loaded
