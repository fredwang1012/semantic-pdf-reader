import json
import time

import numpy as np
import pytest

from app.config import settings
from app.library import INDEX_VERSION, DocMeta, Library, NoTextLayer

from .conftest import FakeEmbedder, FakeReranker, make_pdf


# Each page is padded past the chunk minimum so it becomes its own chunk.
def _two_pages(first: str, second: str = "Nothing relevant here.") -> bytes:
    pad = (" The quick brown fox jumps over the lazy dog while the committee reviews the quarterly budget at length "
           "again and again.") * 2
    return make_pdf([[first + pad], [second + pad]])


@pytest.fixture
def lib():
    return Library(settings.docs_dir)


def _blank_pdf() -> bytes:
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(100, 100, 300, 300))
    data = doc.tobytes()
    doc.close()
    return data


def test_add_then_list_and_get(lib, sample_pdf):
    meta = lib.add(sample_pdf, "bio.pdf")
    assert meta.title == "bio"
    assert meta.pages == 2 and meta.chunks >= 2 and meta.embedded is False
    assert lib.get(meta.id) == meta
    assert lib.list() == [meta]
    assert lib.pdf_path(meta.id).read_bytes() == sample_pdf


def test_adding_the_same_bytes_twice_is_a_no_op(lib, sample_pdf):
    first = lib.add(sample_pdf, "a.pdf")
    second = lib.add(sample_pdf, "b.pdf")
    assert second.id == first.id
    assert [p.name for p in settings.docs_dir.iterdir()] == [first.id]


def test_pdf_without_text_is_rejected_and_leaves_nothing(lib):
    with pytest.raises(NoTextLayer):
        lib.add(_blank_pdf(), "scan.pdf")
    assert not settings.docs_dir.exists() or list(settings.docs_dir.iterdir()) == []


def test_delete_removes_folder_and_cached_index(lib, sample_pdf):
    meta = lib.add(sample_pdf, "a.pdf")
    lib.index(meta.id)
    lib.delete(meta.id)
    assert not (settings.docs_dir / meta.id).exists()
    assert meta.id not in lib._indexes
    with pytest.raises(KeyError):
        lib.get(meta.id)
    with pytest.raises(KeyError):
        lib.delete(meta.id)


@pytest.mark.parametrize("bad", ["../etc", "short", "G" * 16, "0123456789abcdef0", ""])
def test_malformed_ids_raise_key_error(lib, bad):
    for call in (lib.get, lib.pdf_path, lib.index, lib.delete):
        with pytest.raises(KeyError):
            call(bad)


def test_embedded_documents_search_in_hybrid_mode(sample_pdf):
    lib = Library(settings.docs_dir, FakeEmbedder())
    meta = lib.add(sample_pdf, "a.pdf")
    assert meta.embedded is True
    assert lib.index(meta.id).mode == "hybrid"
    assert lib.index(meta.id).search("how do plants make food")[0].chunk.page == 1


def test_a_fresh_library_on_the_same_root_still_searches(sample_pdf):
    meta = Library(settings.docs_dir, FakeEmbedder()).add(sample_pdf, "a.pdf")
    again = Library(settings.docs_dir, FakeEmbedder())
    assert again.list() == [meta]
    index = again.index(meta.id)
    assert index.mode == "hybrid"
    assert index.search("Adam optimizer")[0].chunk.page == 2


def test_search_all_groups_by_document(lib):
    plants = lib.add(_two_pages("Photosynthesis lets plants turn sunlight into food."), "plants.pdf")
    rockets = lib.add(_two_pages("Plants and rockets.", "Rockets burn fuel to reach orbit."), "rockets.pdf")
    assert [m.id for m, _, _ in lib.search_all("orbit")] == [rockets.id]
    assert {m.id for m, _, _ in lib.search_all("plants")} == {plants.id, rockets.id}
    assert len(lib.search_all("plants", max_docs=1)) == 1
    assert all(len(hits) <= 1 for _, hits, _ in lib.search_all("plants", k_per_doc=1))
    assert lib.search_all("zebra") == []


def test_search_all_orders_by_query_term_coverage(lib):
    full = lib.add(_two_pages("Rockets burn fuel to reach orbit."), "full.pdf")
    time.sleep(0.01)  # the partial match is newer, so list order alone would put it first
    partial = lib.add(_two_pages("Rockets are loud."), "partial.pdf")
    assert [m.id for m, _, _ in lib.search_all("rockets orbit")] == [full.id, partial.id]


def test_search_all_breaks_coverage_ties_by_reranker_score():
    older = Library(settings.docs_dir).add(_two_pages("Rockets reach orbit."), "older.pdf")
    time.sleep(0.01)
    newer = Library(settings.docs_dir).add(_two_pages("Rockets burn fuel."), "newer.pdf")
    # both top hits score 1.0 after per-document scaling, so without a reranker list order (newest first) decides
    assert [m.id for m, _, _ in Library(settings.docs_dir).search_all("rockets")] == [newer.id, older.id]
    groups = Library(settings.docs_dir, reranker=FakeReranker("orbit")).search_all("rockets")
    assert [m.id for m, _, _ in groups] == [older.id, newer.id]
    assert [hits[0].score for _, hits, _ in groups] == [1.0, 0.0]


def test_search_all_coverage_ignores_stopwords(lib):
    full = lib.add(_two_pages("Rockets burn fuel to reach orbit."), "full.pdf")
    time.sleep(0.01)  # newer, and it shares more words with the query, but only stopwords
    wordy = lib.add(_two_pages("What is the use of rockets in the sky?"), "wordy.pdf")
    assert [m.id for m, _, _ in lib.search_all("what is the orbit of the rockets")] == [full.id, wordy.id]


def test_search_all_skips_a_document_deleted_mid_search(lib, monkeypatch):
    a = lib.add(_two_pages("Rockets burn fuel."), "a.pdf")
    b = lib.add(_two_pages("Rockets reach orbit."), "b.pdf")
    real = lib.index

    def flaky(id_):
        if id_ == a.id:
            raise KeyError(id_)
        return real(id_)

    monkeypatch.setattr(lib, "index", flaky)
    assert [m.id for m, _, _ in lib.search_all("rockets")] == [b.id]


def test_search_all_on_an_empty_library(lib):
    assert lib.search_all("anything") == []


def test_concurrent_adds_of_the_same_pdf_leave_one_complete_folder(lib):
    import threading

    class SlowEmbedder(FakeEmbedder):
        def embed_passages(self, texts):
            time.sleep(0.2)
            return super().embed_passages(texts)

    lib.embedder = SlowEmbedder()
    data = _two_pages("Plants make food from light.")
    results, errors = [], []

    def work():
        try:
            results.append(lib.add(data, "a.pdf"))
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len({m.id for m in results}) == 1 and len(results) == 2
    folders = list(lib.root.iterdir())
    assert [f.name for f in folders] == [results[0].id]
    assert {p.name for p in folders[0].iterdir()} >= {"meta.json", "chunks.json", "doc.pdf"}


def test_add_discards_its_temp_folder_when_the_final_one_appears_first(lib, monkeypatch):
    data = _two_pages("Plants make food from light.")
    first = Library(lib.root).add(data, "a.pdf")
    real_get = Library.get
    calls = {"n": 0}

    def blind_get(self, id_):  # the first check misses, as if another process had not finished yet
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyError(id_)
        return real_get(self, id_)

    monkeypatch.setattr(Library, "get", blind_get)
    assert lib.add(data, "b.pdf").id == first.id
    assert [f.name for f in lib.root.iterdir()] == [first.id]


def test_new_entries_record_the_index_version(lib, sample_pdf):
    meta = lib.add(sample_pdf, "a.pdf")
    assert meta.index_version == INDEX_VERSION
    assert json.loads((lib.root / meta.id / "meta.json").read_text())["index_version"] == INDEX_VERSION


def _age(folder, version: int) -> None:
    """Make a stored document look as an older extractor left it: other chunks, embeddings for them, an old version."""
    (folder / "chunks.json").write_text(
        json.dumps([{"id": "c0", "page": 1, "text": "stale text", "rects": [[1, 0, 0, 1, 1]]}]), encoding="utf-8")
    np.save(folder / "embeddings.npy", np.zeros((1, 2), dtype=np.float32))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    meta["chunks"] = 1
    if version == 1:
        del meta["index_version"]  # version 1 folders were written before the field existed
    else:
        meta["index_version"] = version
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("version", [1, 2])
def test_an_index_from_an_older_version_is_rebuilt_from_the_pdf(sample_pdf, version):
    lib = Library(settings.docs_dir, FakeEmbedder())
    meta = lib.add(sample_pdf, "a.pdf")
    fresh = [c.to_json() for c in lib.index(meta.id).chunks]
    _age(lib.root / meta.id, version)

    again = Library(lib.root, FakeEmbedder())
    assert again.get(meta.id).index_version == version
    index = again.index(meta.id)
    assert [c.to_json() for c in index.chunks] == fresh
    assert index.mode == "hybrid" and len(index.embeddings) == len(fresh)
    assert index.search("how do plants make food")[0].chunk.page == 1
    assert again.get(meta.id) == meta  # the same entry (title, file name, date added), on the current version again
    # the rebuild is saved: a library that opens the folder later reads it as it is
    assert json.loads((lib.root / meta.id / "chunks.json").read_text(encoding="utf-8")) == fresh
    assert len(np.load(lib.root / meta.id / "embeddings.npy")) == len(fresh)


def test_rebuilding_without_an_embedder_drops_the_old_embeddings(sample_pdf):
    meta = Library(settings.docs_dir, FakeEmbedder()).add(sample_pdf, "a.pdf")
    _age(settings.docs_dir / meta.id, 2)
    lib = Library(settings.docs_dir)
    index = lib.index(meta.id)
    assert index.mode == "bm25" and index.search("Adam optimizer")[0].chunk.page == 2
    assert lib.get(meta.id).embedded is False and lib.get(meta.id).index_version == INDEX_VERSION
    assert not (settings.docs_dir / meta.id / "embeddings.npy").exists()


def test_library_search_rebuilds_old_indexes_on_the_way(sample_pdf):
    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    _age(settings.docs_dir / meta.id, 2)
    groups = Library(settings.docs_dir).search_all("Calvin cycle")
    assert [m.id for m, _, _ in groups] == [meta.id] and groups[0][1][0].chunk.page == 1


# --- embeddings for documents added while the library had no embedder -----------------------------------------------

class CountingEmbedder(FakeEmbedder):
    """Records how many passages it was asked to embed."""

    def __init__(self):
        self.passages = 0

    def embed_passages(self, texts):
        self.passages += len(texts)
        return super().embed_passages(texts)


def test_a_document_added_without_an_embedder_is_embedded_when_one_is_there(sample_pdf):
    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    folder = settings.docs_dir / meta.id
    assert meta.embedded is False and not (folder / "embeddings.npy").exists()
    chunks_before = (folder / "chunks.json").read_text(encoding="utf-8")

    emb = CountingEmbedder()
    lib = Library(settings.docs_dir, emb)
    index = lib.index(meta.id)
    assert index.mode == "hybrid"
    # the query shares no word with page 1: only embeddings find it
    assert index.search("how do plants make food")[0].chunk.page == 1
    assert emb.passages == meta.chunks
    # saved, and nothing else about the entry changed
    assert lib.get(meta.id) == DocMeta(**{**meta.to_json(), "embedded": True})
    assert len(np.load(folder / "embeddings.npy")) == meta.chunks
    assert (folder / "chunks.json").read_text(encoding="utf-8") == chunks_before


def test_embeddings_are_made_once_and_kept(sample_pdf):
    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    emb = CountingEmbedder()
    Library(settings.docs_dir, emb).index(meta.id)
    later = CountingEmbedder()
    assert Library(settings.docs_dir, later).index(meta.id).mode == "hybrid"
    assert emb.passages == meta.chunks and later.passages == 0


def test_without_an_embedder_a_keyword_only_document_stays_as_it_is(sample_pdf):
    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    lib = Library(settings.docs_dir)
    assert lib.index(meta.id).mode == "bm25"
    assert lib.get(meta.id).embedded is False and not (settings.docs_dir / meta.id / "embeddings.npy").exists()


def test_an_embedder_that_fails_leaves_keyword_search_and_a_later_load_tries_again(sample_pdf):
    class Broken(FakeEmbedder):
        def embed_passages(self, texts):
            raise RuntimeError("out of memory")

    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    lib = Library(settings.docs_dir, Broken())
    index = lib.index(meta.id)
    assert index.mode == "bm25" and index.search("Adam optimizer")[0].chunk.page == 2
    assert lib.get(meta.id).embedded is False and not (settings.docs_dir / meta.id / "embeddings.npy").exists()
    assert Library(settings.docs_dir, FakeEmbedder()).index(meta.id).mode == "hybrid"


def test_an_entry_marked_embedded_whose_embeddings_are_gone_is_embedded_again(sample_pdf):
    meta = Library(settings.docs_dir, FakeEmbedder()).add(sample_pdf, "a.pdf")
    (settings.docs_dir / meta.id / "embeddings.npy").unlink()
    emb = CountingEmbedder()
    assert Library(settings.docs_dir, emb).index(meta.id).mode == "hybrid"
    assert emb.passages == meta.chunks


def test_library_search_embeds_keyword_only_documents_on_the_way(sample_pdf):
    meta = Library(settings.docs_dir).add(sample_pdf, "a.pdf")
    groups = Library(settings.docs_dir, FakeEmbedder()).search_all("how do plants make food")
    assert [(m.id, mode) for m, _, mode in groups] == [(meta.id, "hybrid")] and groups[0][1][0].chunk.page == 1
