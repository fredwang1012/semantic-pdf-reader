"""The visual page retriever: scoring, the page index, rendering, the cache and loading the encoder. No real model."""
import numpy as np
import pymupdf
import pytest

from app import visual
from app.config import settings
from app.retrieval import document_order
from app.visual import PageIndex, build_page_index, render_pages

from .conftest import FakePageEncoder, make_pdf

SIZE = (612.0, 792.0)
WORDS = {"red": [1.0, 0.0], "blue": [0.0, 1.0]}


class OneVectorPerWord:
    """Stands in for the model on the question side: each known word becomes one vector."""
    name = "words"

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([WORDS[w] for w in text.split()], dtype=np.float32)

    def embed_pages(self, images: list[bytes]) -> list[np.ndarray]:
        raise AssertionError("this test gives the page vectors itself")


def index(*pages: list[list[float]]) -> PageIndex:
    return PageIndex([np.array(p, dtype=np.float32) for p in pages], [SIZE] * len(pages), OneVectorPerWord())


# --- scoring ----------------------------------------------------------------------------------------------------------

def test_a_page_scores_the_sum_of_each_question_vectors_best_match():
    # page 1 holds the single best match for "red" but nothing for "blue"; page 2 matches both moderately
    ix = index([[1.0, 0.0], [0.9, 0.1]], [[0.7, 0.7]])
    assert ix.scores("red blue") == pytest.approx([1.0 + 0.1, 0.7 + 0.7])
    assert [h.chunk.page for h in ix.search("red blue", 2)] == [2, 1]
    assert [h.chunk.page for h in ix.search("red", 2)] == [1, 2]


def test_pages_with_different_numbers_of_vectors_keep_their_own():
    # the best "blue" match of each page sits at an edge of its run of vectors
    ix = index([[0.1, 0.2], [0.1, 0.1], [0.1, 0.9]], [[0.1, 0.5]], [[0.1, 0.7], [0.1, 0.3]])
    assert ix.scores("blue") == pytest.approx([0.9, 0.5, 0.7])
    assert [h.chunk.page for h in ix.search("blue", 3)] == [1, 3, 2]


def test_a_hit_is_the_whole_page():
    (hit,) = index([[1.0, 0.0]], [[0.0, 1.0]]).search("blue", 1)
    assert hit.chunk.page == 2 and hit.chunk.rects == [[2, 0.0, 0.0, 612.0, 792.0]]
    assert hit.score == pytest.approx(1.0)


def test_search_cuts_to_k_and_returns_nothing_for_no_question():
    ix = index([[1.0, 0.0]], [[0.9, 0.0]], [[0.8, 0.0]])
    assert [h.chunk.page for h in ix.search("red", 2)] == [1, 2]
    assert ix.search("   ", 3) == [] and ix.search("red", 0) == []
    assert PageIndex([], [], OneVectorPerWord()).search("red", 3) == []


def test_the_index_counts_pages_and_the_size_of_its_vectors():
    ix = index([[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5]])
    assert len(ix.chunks) == 2
    assert ix.embeddings.shape == (3, 2) and ix.embeddings.nbytes == 3 * 2 * 4   # stored as float32


@pytest.mark.parametrize("vectors, sizes, problem", [
    ([np.zeros((0, 2))], [SIZE], "page 1 has no vectors"),
    ([np.ones((1, 2)), np.ones(2)], [SIZE, SIZE], "page 2"),
    ([np.ones((1, 2))], [], "1 pages of vectors for 0 page sizes"),
])
def test_bad_page_vectors_are_refused(vectors, sizes, problem):
    with pytest.raises(ValueError, match=problem):
        PageIndex(vectors, sizes, OneVectorPerWord())


def test_a_library_search_ranks_pdfs_by_their_best_pages_score():
    # a page hit has no text, so the reader's order for PDFs (words covered, then score) comes down to the score
    a, b = index([[0.5, 0.0]]).search("red", 1), index([[0.9, 0.0]]).search("red", 1)
    key = document_order("red")
    assert key(b) > key(a)


# --- saving -----------------------------------------------------------------------------------------------------------

def test_a_saved_index_searches_the_same(tmp_path):
    ix = index([[0.1, 0.2], [0.1, 0.9]], [[0.1, 0.5]], [[0.3, 0.7]])
    ix.save(tmp_path / "pages.npz")
    back = PageIndex.load(tmp_path / "pages.npz", OneVectorPerWord())
    assert [(h.chunk.page, h.score) for h in back.search("blue", 3)] == \
        [(h.chunk.page, h.score) for h in ix.search("blue", 3)]
    assert back.chunks == ix.chunks


# --- rendering --------------------------------------------------------------------------------------------------------

def test_every_page_is_rendered_as_a_png_with_its_size(tmp_path):
    pdf = tmp_path / "two.pdf"
    pdf.write_bytes(make_pdf())
    pages = list(render_pages(pdf))
    assert [(w, h) for _, w, h in pages] == [SIZE, SIZE]
    for png, _, _ in pages:
        picture = pymupdf.Pixmap(png)
        assert picture.width == round(612 * visual.RENDER_DPI / 72)
    assert pages[0][0] != pages[1][0]   # the two pages hold different text


# --- building, with the cache ----------------------------------------------------------------------------------------

def test_building_embeds_each_page_once_and_in_order(tmp_path):
    pdf = tmp_path / "two.pdf"
    pdf.write_bytes(make_pdf())
    encoder = FakePageEncoder()
    ix = build_page_index(pdf, encoder)
    assert encoder.pages_embedded == 2 and len(ix.chunks) == 2
    assert [h.chunk.page for h in ix.search("plants light", 1)] == [1]
    assert [h.chunk.page for h in ix.search("gradient descent", 1)] == [2]


def test_a_cached_pdf_is_not_embedded_again(tmp_path):
    pdf, cache = tmp_path / "two.pdf", tmp_path / "cache"
    pdf.write_bytes(make_pdf())
    first = FakePageEncoder()
    build_page_index(pdf, first, cache)
    again = FakePageEncoder()
    ix = build_page_index(pdf, again, cache)
    assert first.pages_embedded == 2 and again.pages_embedded == 0
    assert [h.chunk.page for h in ix.search("gradient descent", 1)] == [2]


def test_the_cache_is_not_used_for_a_changed_pdf_or_another_model(tmp_path):
    pdf, cache = tmp_path / "two.pdf", tmp_path / "cache"
    pdf.write_bytes(make_pdf())
    build_page_index(pdf, FakePageEncoder(), cache)

    other_model = FakePageEncoder()
    other_model.name = "another-model"
    build_page_index(pdf, other_model, cache)
    assert other_model.pages_embedded == 2

    pdf.write_bytes(make_pdf([["A different page."]]))
    changed = FakePageEncoder()
    assert len(build_page_index(pdf, changed, cache).chunks) == 1 and changed.pages_embedded == 1


# --- loading the encoder ---------------------------------------------------------------------------------------------

@pytest.fixture
def construct(monkeypatch):
    """Replaces the model class with `make`; returns the (model name, four_bit) pairs it was asked to load."""
    def install(make):
        asked = []

        def build(name, four_bit):
            asked.append((name, four_bit))
            return make()
        monkeypatch.setattr(visual, "ColQwenEncoder", build)
        monkeypatch.setattr(visual, "_failed", False)
        return asked

    return install


def test_the_encoder_is_loaded_once_with_the_settings(construct, monkeypatch):
    monkeypatch.setattr(settings, "visual_model", "some/model")
    monkeypatch.setattr(settings, "visual_4bit", True)
    asked = construct(FakePageEncoder)
    first = visual.get_page_encoder()
    assert isinstance(first, FakePageEncoder) and visual.get_page_encoder() is first
    assert asked == [("some/model", True)]


@pytest.mark.parametrize("error", [ImportError("no sentence_transformers"), OSError("cannot download")])
def test_an_encoder_that_cannot_be_loaded_is_none_and_is_not_retried(construct, error):
    def fail():
        raise error
    asked = construct(fail)
    assert visual.get_page_encoder() is None and visual.get_page_encoder() is None
    assert len(asked) == 1
