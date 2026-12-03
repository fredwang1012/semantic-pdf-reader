"""Reranking: loading the model, the reordering itself, the filter, the failure fallback and the library's use of it.
No real model."""
import pytest

from app.config import settings
from app import reranker
from app.library import Library
from app.retrieval import Index

from .conftest import FakeReranker, make_chunk, make_pdf


# --- loading ----------------------------------------------------------------------------------------------------------

@pytest.fixture
def construct(monkeypatch):
    """Replaces the model class with `make`; returns the model names it was asked to load."""
    def install(make):
        names = []

        def build(name):
            names.append(name)
            return make()
        monkeypatch.setattr(reranker, "CrossEncoderReranker", build)
        return names

    return install


def test_off_returns_none_and_never_loads(construct):
    names = construct(lambda: FakeReranker("x"))
    assert reranker.get_reranker() is None
    assert names == []


def test_auto_loads_the_configured_model_once_and_shares_it(construct, monkeypatch):
    monkeypatch.setattr(settings, "rerank", "auto")
    monkeypatch.setattr(settings, "rerank_model", "some/cross-encoder")
    names = construct(lambda: FakeReranker("x"))
    first = reranker.get_reranker()
    assert isinstance(first, FakeReranker)
    assert reranker.get_reranker() is first
    assert names == ["some/cross-encoder"]


@pytest.mark.parametrize("error", [ImportError("no sentence_transformers"), OSError("offline")])
def test_a_model_that_cannot_load_gives_none_and_is_not_retried(construct, monkeypatch, error):
    monkeypatch.setattr(settings, "rerank", "auto")

    def boom():
        raise error

    names = construct(boom)
    assert reranker.get_reranker() is None
    assert reranker.get_reranker() is None
    assert len(names) == 1


def test_force_loads_the_model_although_reranking_is_off(construct):
    names = construct(lambda: FakeReranker("x"))
    assert reranker.get_reranker() is None and names == []
    assert isinstance(reranker.get_reranker(force=True), FakeReranker)
    assert names == [settings.rerank_model]


def test_the_default_model_is_the_small_multilingual_one():
    assert type(settings).model_fields["rerank_model"].default == "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    assert type(settings).model_fields["rerank_depth"].default == 30


# --- Index.reranked ---------------------------------------------------------------------------------------------------

def small_index() -> Index:
    return Index([make_chunk(0, "widgets widgets hum"), make_chunk(1, "widgets and gears", page=2),
                  make_chunk(2, "widgets gears gears", page=3)])


def test_reranked_reorders_the_first_stage_candidates():
    index = small_index()
    assert index.search("widgets", 3)[0].chunk.id == "c0"
    rr = FakeReranker("gears")
    hits = index.reranked("widgets", 2, rr, depth=3)
    assert [h.chunk.id for h in hits] == ["c2", "c1"] and hits[0].score == 2.0
    assert len(rr.seen) == 3  # `depth` candidates, not k


def test_reranked_never_sees_more_than_the_first_stage_offers():
    index = small_index()
    rr = FakeReranker("gears")
    assert [h.chunk.id for h in index.reranked("widgets", 1, rr, depth=1)] == ["c0"]
    assert rr.seen == ["widgets widgets hum"]
    assert index.reranked("zzz", 3, rr, depth=3) == [] and len(rr.seen) == 1


def test_reranked_respects_the_allow_mask():
    index = small_index()
    rr = FakeReranker("gears")
    hits = index.reranked("widgets", 5, rr, depth=2, allow=[True, True, False])
    assert [h.chunk.id for h in hits] == ["c1", "c0"]
    assert "widgets gears gears" not in rr.seen


def test_reranked_scores_the_search_text():
    chunks = [make_chunk(0, "widgets hum"), make_chunk(1, "widgets whirr")]
    index = Index(chunks, texts=["Paper A | widgets hum", "Paper on gears | widgets whirr"])
    rr = FakeReranker("gears")
    assert [h.chunk.id for h in index.reranked("widgets", 2, rr, depth=2)] == ["c1", "c0"]
    assert set(rr.seen) == set(index.texts)


def test_reranker_failure_keeps_first_stage_order():
    class Broken:
        def score(self, query, texts):
            raise RuntimeError("boom")

    index = small_index()
    first = index.search("widgets", 2)
    assert [(h.chunk.id, h.score) for h in index.reranked("widgets", 2, Broken(), 3)] == \
        [(h.chunk.id, h.score) for h in first]


def test_bm25_reranking_never_brings_back_a_chunk_that_shares_only_stopwords():
    index = Index([make_chunk(0, "what is the point of the gears gears gears"), make_chunk(1, "rockets reach orbit")])
    hits = index.reranked("what is the orbit of the rockets", 2, FakeReranker("gears"), depth=5)
    assert [h.chunk.id for h in hits] == ["c1"]


# --- the library ------------------------------------------------------------------------------------------------------

def _two_pages() -> bytes:
    pad = " The quick brown fox jumps over the lazy dog while the committee reviews the quarterly budget at length." * 3
    return make_pdf([["Rockets burn fuel. Rockets are loud." + pad], ["Rockets reach orbit." + pad]])


def test_library_search_reranks_only_with_a_reranker():
    plain = Library(settings.docs_dir)
    meta = plain.add(_two_pages(), "rockets.pdf")
    assert [h.chunk.page for h in plain.search(meta.id, "rockets")] == [1, 2]
    rr = FakeReranker("orbit")
    ranked = Library(settings.docs_dir, reranker=rr).search(meta.id, "rockets")
    assert [h.chunk.page for h in ranked] == [2, 1] and [h.score for h in ranked] == [1.0, 0.0]
    assert len(rr.seen) == 2


def test_library_search_offers_the_reranker_rerank_depth_candidates(monkeypatch):
    monkeypatch.setattr(settings, "rerank_depth", 1)
    rr = FakeReranker("orbit")
    lib = Library(settings.docs_dir, reranker=rr)
    meta = lib.add(_two_pages(), "rockets.pdf")
    assert [h.chunk.page for h in lib.search(meta.id, "rockets", k=1)] == [1]  # page 2 was never offered
    assert len(rr.seen) == 1


def test_library_search_of_an_unknown_document_raises_key_error():
    with pytest.raises(KeyError):
        Library(settings.docs_dir).search("0123456789abcdef", "rockets")
