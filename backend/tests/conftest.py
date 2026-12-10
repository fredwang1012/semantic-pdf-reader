import numpy as np
import pymupdf
import pytest

from app import reranker, visual
from app.chunks import Chunk
from app.config import settings
from app.retrieval import tokenize

# Two pages on unrelated topics, so a search can be checked by the page it lands on.
PAGE_TEXTS = [
    [
        ("Photosynthesis converts light energy into chemical energy stored in glucose. Chlorophyll in the "
         "chloroplast absorbs mostly red and blue light and reflects green."),
        "The Calvin cycle fixes carbon dioxide into sugar using ATP and NADPH produced by the light reactions.",
        "Stomata on the underside of a leaf open to let carbon dioxide in and water vapour out.",
    ],
    [
        ("Gradient descent minimises a loss by stepping against its gradient. The learning rate controls the "
         "step size: too large and training diverges, too small and it crawls."),
        "Adam keeps running averages of the gradient and its square to adapt the step size per parameter.",
        "Momentum smooths noisy updates by adding a fraction of the previous update to the current one.",
    ],
]


def make_pdf(pages: list[list[str]] = PAGE_TEXTS, title: str = "", rotation: int = 0) -> bytes:
    doc = pymupdf.open()
    for n, paras in enumerate(pages, start=1):
        page = doc.new_page(width=612, height=792)
        y = 72
        for para in paras:
            box = pymupdf.Rect(72, y, 540, y + 120)
            page.insert_textbox(box, para, fontsize=11)
            y += 140
        page.insert_text((300, 760), str(n), fontsize=9)  # a page number footer, which extraction drops
        page.set_rotation(rotation)  # /Rotate only: the content stays where it was drawn in the unrotated page
    if title:
        doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def sample_pdf() -> bytes:
    return make_pdf()


def make_chunk(n: int, text: str, page: int = 1) -> Chunk:
    """A chunk for tests that need no PDF behind it."""
    return Chunk(id=f"c{n}", page=page, text=text, rects=[[page, 0, 0, 10, 10]])


TWO_COLUMN_TITLE = "Reading order on a page that sets its text in two columns"
TWO_COLUMN_LEFT = [
    "Left one. Imitation learning copies an expert from demonstrations, without a reward signal to guide it.",
    "Left two. Behaviour cloning treats that as supervised learning over pairs of states and actions.",
    "Left three. Small errors compound, because the learner drifts into states the expert never visited.",
]
TWO_COLUMN_RIGHT = [
    "Right one. Dataset aggregation asks the expert to label the states that the learner itself reaches.",
    "Right two. Each round adds those labels to the training set and fits the policy again from scratch.",
    "Right three. The policy then recovers from its own mistakes, at the cost of querying the expert often.",
]


def make_two_column_pdf(rotation: int = 0, sideways: bool = False) -> bytes:
    """A title across the page, then two columns of three paragraphs each.

    The right column is drawn before the left one and the paragraph gaps line up across the columns, so neither the
    order in the file nor a top-to-bottom sort is the reading order.
    `sideways` draws the same layout turned a quarter, running up the unrotated page, as a landscape page does; such
    a page is shown upright with rotation=90.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    def draw(x0, y0, x1, y1, text, size):
        # a box in the page as read, placed in the unrotated page: turned a quarter when the text runs up it
        box = pymupdf.Rect(y0, 792 - x1, y1, 792 - x0) if sideways else pymupdf.Rect(x0, y0, x1, y1)
        assert page.insert_textbox(box, text, fontsize=size, rotate=90 if sideways else 0) >= 0

    draw(72, 72, 540, 100, TWO_COLUMN_TITLE, 13)
    for x, column in ((322, TWO_COLUMN_RIGHT), (72, TWO_COLUMN_LEFT)):
        for row, text in enumerate(column):
            draw(x, 130 + 120 * row, x + 218, 230 + 120 * row, text, 10)
    page.set_rotation(rotation)
    data = doc.tobytes()
    doc.close()
    return data


LIGATURE_TEXT = "An eﬃcient and speciﬁc workﬂow"   # with the single glyphs for ffi, fi and fl


def make_ligature_pdf() -> bytes:
    """One line whose "ffi", "fi" and "fl" are stored as ligature characters, as typeset papers store them."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    writer = pymupdf.TextWriter(page.rect)
    writer.append((72, 100), LIGATURE_TEXT, font=pymupdf.Font("helv"), fontsize=11)
    writer.write_text(page)
    data = doc.tobytes()
    doc.close()
    return data


class FakeEmbedder:
    """Concept vectors: words map to shared dimensions, so "plants making food" lands near photosynthesis without
    sharing a single word with it (what BM25 alone would miss)."""
    CONCEPTS = (
        frozenset({"photosynthesis", "plants", "plant", "chlorophyll", "light", "glucose", "food", "leaves", "sugar"}),
        frozenset({"gradient", "descent", "optimizer", "optimiser", "learning", "rate", "adam", "training", "step"}),
    )

    def _vec(self, text: str) -> np.ndarray:
        words = set(text.lower().replace(".", " ").replace(",", " ").split())
        v = np.array([len(words & c) for c in self.CONCEPTS], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])


class FakeReranker:
    """Scores a passage by how often `word` occurs in it, whatever the query, so it can disagree with the first stage.
    Records every passage it is shown."""
    def __init__(self, word: str):
        self.word = word
        self.seen: list[str] = []

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        self.seen.extend(texts)
        return np.array([tokenize(t).count(self.word) for t in texts], dtype=float)


class FakePageEncoder:
    """Stands in for the visual model. It cannot see a page, so it goes by the order pages arrive in: odd pages are
    about plants and even pages about optimisers, which is what `make_pdf`'s two pages hold. A question becomes one
    vector per word."""
    name = "fake-pages"

    def __init__(self):
        self.pages_embedded = 0

    def embed_pages(self, images: list[bytes]) -> list[np.ndarray]:
        vectors = []
        for png in images:
            assert png.startswith(b"\x89PNG"), "pages are handed over as PNG pictures"
            page = np.zeros((3, 2), dtype=np.float32)
            page[:, self.pages_embedded % 2] = 1.0
            self.pages_embedded += 1
            vectors.append(page)
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        words = text.lower().replace("?", " ").split()
        return np.array([[float(w in c) for c in FakeEmbedder.CONCEPTS] for w in words], dtype=np.float32)


@pytest.fixture(autouse=True)
def _isolated_data_dir(monkeypatch, tmp_path):
    """Every test gets its own library folder and never loads the real embedding, reranker or page model."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "embed", "off")
    monkeypatch.setattr(settings, "rerank", "off")
    monkeypatch.setattr(reranker, "_loaded", None)
    monkeypatch.setattr(reranker, "_failed", False)
    monkeypatch.setattr(settings, "visual_cache", None)
    monkeypatch.setattr(visual, "_loaded", None)
    monkeypatch.setattr(visual, "_failed", True)   # a test that wants the page encoder installs a fake one
    from app import main
    monkeypatch.setattr(main, "_library", None)
