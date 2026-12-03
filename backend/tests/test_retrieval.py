import pytest

from app.retrieval import Index
from app.chunks import Chunk, make_chunks
from app.pdftext import extract

from .conftest import FakeEmbedder, make_ligature_pdf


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


def _chunk(i, text):
    return Chunk(id=f"c{i}", page=1, text=text, rects=[[1, 0, 0, 10, 10]])


def test_bm25_single_chunk_document_matches_its_own_word():
    hits = Index([_chunk(0, "Rockets burn fuel.")]).search("rockets")
    assert len(hits) == 1 and hits[0].score == 1.0


def test_bm25_chunks_that_all_contain_the_term_all_match():
    index = Index([_chunk(0, "rockets burn fuel"), _chunk(1, "rockets reach orbit")])
    assert len(index.search("rockets")) == 2


def test_bm25_query_matching_no_word_returns_nothing():
    index = Index([_chunk(0, "rockets burn fuel"), _chunk(1, "plants need light")])
    assert index.search("zebra") == []


def test_a_word_typeset_with_a_ligature_is_found_by_its_plain_spelling():
    index = Index(make_chunks(extract(make_ligature_pdf())[0]))
    for word in ("efficient", "specific", "workflow"):
        assert len(index.search(word)) == 1
