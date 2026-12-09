import numpy as np
import pytest

from app.chunks import make_chunks
from app.pdftext import extract
from app.retrieval import Index

from .conftest import FakeEmbedder, make_chunk, make_ligature_pdf


@pytest.fixture
def chunks(sample_pdf):
    return make_chunks(extract(sample_pdf)[0])


@pytest.fixture
def bm25_index(chunks):
    return Index(chunks)


@pytest.fixture
def hybrid_index(chunks):
    emb = FakeEmbedder()
    return Index(chunks, emb.embed_passages([c.text for c in chunks]), emb)


def test_bm25_ranks_the_matching_page_first(bm25_index):
    hits = bm25_index.search("Adam optimizer")
    assert bm25_index.mode == "bm25"
    assert hits[0].chunk.page == 2


@pytest.mark.parametrize("index_fixture", ["bm25_index", "hybrid_index"])
def test_exact_term_finds_its_page_in_both_modes(index_fixture, request):
    index = request.getfixturevalue(index_fixture)
    assert index.search("NADPH")[0].chunk.page == 1


def test_hybrid_finds_a_paraphrase_that_bm25_misses(bm25_index, hybrid_index):
    query = "how do plants make food"
    assert hybrid_index.mode == "hybrid"
    assert hybrid_index.search(query)[0].chunk.page == 1
    assert [h for h in bm25_index.search(query) if h.chunk.page == 1] == []


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_blank_query_returns_nothing(hybrid_index, bm25_index, query):
    assert hybrid_index.search(query) == []
    assert bm25_index.search(query) == []


def test_mismatched_embeddings_fall_back_to_bm25(chunks):
    emb = FakeEmbedder()
    index = Index(chunks, emb.embed_passages(["only one"]), emb)
    assert index.mode == "bm25"
    assert index.search("NADPH")[0].chunk.page == 1


def test_empty_index_searches_to_nothing():
    assert Index([]).search("anything") == []


def test_bm25_single_chunk_document_matches_its_own_word():
    hits = Index([make_chunk(0, "Rockets burn fuel.")]).search("rockets")
    assert len(hits) == 1 and hits[0].score == 1.0


def test_bm25_chunks_that_all_contain_the_term_all_match():
    index = Index([make_chunk(0, "rockets burn fuel"), make_chunk(1, "rockets reach orbit")])
    assert len(index.search("rockets")) == 2


def test_bm25_query_matching_no_word_returns_nothing():
    index = Index([make_chunk(0, "rockets burn fuel"), make_chunk(1, "plants need light")])
    assert index.search("zebra") == []


def test_bm25_does_not_match_on_stopwords_alone():
    wordy = make_chunk(0, "what is the use of this in the sky and what is it for")
    index = Index([wordy, make_chunk(1, "rockets reach orbit")])
    assert [h.chunk.id for h in index.search("what is the orbit of the rockets")] == ["c1"]
    assert [h.chunk.id for h in index.search("what is the")] == ["c0"]  # a query of stopwords only still searches


def test_bm25_fills_k_with_matches_ranked_below_a_chunk_that_shares_only_stopwords():
    wordy = make_chunk(0, "the the the the of of of of")
    index = Index([wordy, make_chunk(1, "a long passage about many other things that mentions an orbit once")])
    assert [h.chunk.id for h in index.search("the of the of orbit", k=1)] == ["c1"]


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_returns_nothing(bm25_index, hybrid_index, k):
    assert bm25_index.search("NADPH", k) == [] and hybrid_index.search("NADPH", k) == []


# --- search text ------------------------------------------------------------------------------------------------------

def test_search_text_is_searched_and_the_chunk_text_is_left_alone():
    chunks = [make_chunk(0, "The core decides when to stop."), make_chunk(1, "Gears turn slowly.")]
    index = Index(chunks, texts=["Neural Programmer | 3 Model | " + chunks[0].text, "Clockwork | " + chunks[1].text])
    assert Index(chunks).search("programmer") == []
    (hit,) = index.search("programmer")
    assert hit.chunk is chunks[0] and hit.chunk.text == "The core decides when to stop."
    assert [h.chunk.id for h in index.search("clockwork")] == ["c1"]


def test_search_text_defaults_to_the_chunk_text_and_must_match_the_chunks():
    chunks = [make_chunk(0, "rockets burn fuel")]
    assert Index(chunks).texts == ["rockets burn fuel"]
    with pytest.raises(ValueError):
        Index(chunks, texts=["one", "two"])


# --- filter -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("index_fixture", ["bm25_index", "hybrid_index"])
def test_allow_mask_filters_before_the_cut_to_k(index_fixture, request):
    index = request.getfixturevalue(index_fixture)
    best = index.search("light step", 1)[0].chunk   # "light" is on page 1 and "step" on page 2
    allow = np.array([c is not best for c in index.chunks])
    hits = index.search("light step", 1, allow)
    assert len(hits) == 1 and hits[0].chunk is not best  # the next best takes its place
    only_page_1 = [c.page == 1 for c in index.chunks]    # a plain list works too
    assert {h.chunk.page for h in index.search("light step", 5, only_page_1)} == {1}
    assert index.search("light step", 5, [False] * len(index.chunks)) == []


# --- failures ---------------------------------------------------------------------------------------------------------

def test_a_query_that_cannot_be_embedded_falls_back_to_bm25(chunks):
    class Flaky(FakeEmbedder):
        def embed_query(self, text):
            raise RuntimeError("out of memory")

    emb = Flaky()
    index = Index(chunks, emb.embed_passages([c.text for c in chunks]), emb)
    assert index.mode == "hybrid"
    assert index.search("NADPH")[0].chunk.page == 1
    assert index.mode == "bm25"                              # and says so from then on
    assert index.search("how do plants make food") == []     # no shared word: BM25 rules apply


def test_a_word_typeset_with_a_ligature_is_found_by_its_plain_spelling():
    index = Index(make_chunks(extract(make_ligature_pdf())[0]))
    for word in ("efficient", "specific", "workflow"):
        assert len(index.search(word)) == 1
