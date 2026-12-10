import json

import pytest

from app import evaluate
from app.chunks import Chunk
from app.retrieval import Hit

from .conftest import FakeEmbedder, FakePageEncoder, FakeReranker, make_chunk, make_pdf


def hit(*pages: int) -> Hit:
    return Hit(Chunk("c", pages[0], "t", [[p, 0, 0, 1, 1] for p in pages]), 1.0)


def test_recall_at_k():
    ranks = [1, 3, None, 2]
    assert evaluate.recall_at_k(ranks, 1) == 0.25
    assert evaluate.recall_at_k(ranks, 2) == 0.5
    assert evaluate.recall_at_k(ranks, 10) == 0.75


def test_metrics_all_missing_and_empty():
    assert evaluate.recall_at_k([None, None], 5) == 0.0
    assert evaluate.mrr([None, None]) == 0.0
    assert evaluate.recall_at_k([], 5) == 0.0
    assert evaluate.mrr([]) == 0.0


def test_mrr():
    assert evaluate.mrr([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_percentile():
    assert evaluate.percentile([], 95) == 0.0
    assert evaluate.percentile([5.0], 95) == 5.0
    assert evaluate.percentile(list(map(float, range(1, 101))), 95) == 95.0


def test_rank_of_uses_any_page_in_rects():
    hits = [hit(1), hit(2), hit(3, 4)]
    assert evaluate.rank_of(hits, [1]) == 1
    assert evaluate.rank_of(hits, [4]) == 3          # second page of a chunk that spans pages 3-4
    assert evaluate.rank_of(hits, [2, 4]) == 2       # any listed page counts; the first match wins
    assert evaluate.rank_of(hits, [9]) is None
    assert evaluate.rank_of([], [1]) is None


def _setup(tmp_path, extra=()):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "sample.pdf").write_bytes(make_pdf())
    rows = [
        {"question": "How does the Calvin cycle fix carbon dioxide?", "file": "sample.pdf", "pages": [1]},
        {"question": "What does Adam do with running averages of the gradient?", "file": "sample.pdf", "pages": [2]},
        *extra,
    ]
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return folder, questions


def test_main_bm25_end_to_end(tmp_path, capsys):
    folder, questions = _setup(tmp_path)
    out = tmp_path / "out.json"
    args = [str(folder), str(questions), "--k", "1", "3", "--retrievers", "bm25", "--json", str(out)]
    assert evaluate.main(args) == 0
    stdout = capsys.readouterr().out
    header = stdout.splitlines()[0]
    for col in ("Retriever", "R@1", "R@3", "MRR", "Median ms", "p95 ms", "Build s", "Chunks", "Embedding bytes"):
        assert col in header
    row = stdout.splitlines()[2].split("|")
    assert row[1].strip() == "bm25" and row[2].strip() == "1.000"
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    assert result["recall@1"] == 1.0 and result["embedding_bytes"] == 0
    assert [r["rank"] for r in result["ranks"]] == [1, 1]


def test_missing_pdf_counts_as_not_found(tmp_path, capsys):
    extra = [{"question": "anything", "file": "gone.pdf", "pages": [1]}]
    folder, questions = _setup(tmp_path, extra)
    assert evaluate.main([str(folder), str(questions), "--k", "1", "--retrievers", "bm25"]) == 0
    captured = capsys.readouterr()
    assert "gone.pdf not found" in captured.err
    assert captured.out.splitlines()[2].split("|")[2].strip() == "0.667"


def test_hybrid_skipped_without_embedder(tmp_path, capsys):
    folder, questions = _setup(tmp_path)
    assert evaluate.main([str(folder), str(questions), "--k", "1"]) == 0
    captured = capsys.readouterr()
    assert "hybrid skipped" in captured.err
    assert "bm25+rerank skipped: no reranker" in captured.err and "hybrid+rerank skipped" in captured.err
    assert [r.split("|")[1].strip() for r in captured.out.splitlines()[2:]] == ["bm25"]


def test_hybrid_with_injected_embedder(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "get_embedder", FakeEmbedder)
    folder, questions = _setup(tmp_path)
    assert evaluate.main([str(folder), str(questions), "--k", "1"]) == 0
    rows = capsys.readouterr().out.splitlines()[2:]
    assert [r.split("|")[1].strip() for r in rows] == ["bm25", "hybrid"]
    assert int(rows[1].split("|")[-2]) > 0   # embedding bytes


def test_rerank_retrievers_run_with_injected_models(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(evaluate, "get_reranker", lambda: FakeReranker("momentum"))  # always prefers page 2
    folder, questions = _setup(tmp_path)
    out = tmp_path / "out.json"
    assert evaluate.main([str(folder), str(questions), "--k", "1", "3", "--json", str(out)]) == 0
    rows = capsys.readouterr().out.splitlines()[2:]
    assert [r.split("|")[1].strip() for r in rows] == ["bm25", "hybrid", "bm25+rerank", "hybrid+rerank"]
    ranks = {r["retriever"]: [q["rank"] for q in r["ranks"]] for r in json.loads(out.read_text(encoding="utf-8"))}
    assert ranks["bm25"] == [1, 1]
    assert ranks["hybrid+rerank"] == [2, 1]
    # the page 2 chunk shares only stopwords with question 1, so BM25-only search never offers it to the reranker
    assert ranks["bm25+rerank"] == [1, 1]


def test_hybrid_rerank_needs_the_embedder_too(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "get_reranker", lambda: FakeReranker("momentum"))
    folder, questions = _setup(tmp_path)
    assert evaluate.main([str(folder), str(questions), "--retrievers", "hybrid+rerank"]) == 1
    err = capsys.readouterr().err
    assert "hybrid+rerank skipped: no embedder" in err and "no retriever ran" in err


# --- input errors: a message and exit code 2, never a traceback ---------------------------------------------------

GOOD = {"question": "How does the Calvin cycle fix carbon dioxide?", "file": "sample.pdf", "pages": [1]}


def _run(tmp_path, capsys, lines: list[str] | None = None, args: tuple[str, ...] = ()):
    """Run the CLI on a folder holding sample.pdf and a question file made of `lines`; (exit code, stdout, stderr)."""
    folder = tmp_path / "pdfs"
    folder.mkdir(exist_ok=True)
    (folder / "sample.pdf").write_bytes(make_pdf())
    questions = tmp_path / "q.jsonl"
    if lines is not None:
        questions.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code = evaluate.main([str(folder), str(questions), "--retrievers", "bm25", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_a_line_that_is_not_json_is_named(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys, [json.dumps(GOOD), '{"question": "half a line', json.dumps(GOOD)])
    assert code == 2 and out == ""
    assert "q.jsonl:2: not valid JSON" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("line, problem", [
    ('["a question", "sample.pdf", [1]]', "expected an object"),
    ('"just a string"', "expected an object"),
    ('{"question": "q", "pages": [1]}', 'missing "file"'),
    ('{"file": "sample.pdf"}', 'missing "question", "pages"'),
    ('{"question": "", "file": "sample.pdf", "pages": [1]}', '"question" must be a non-empty string'),
    ('{"question": 7, "file": "sample.pdf", "pages": [1]}', '"question" must be a non-empty string'),
    ('{"question": "q", "file": ["sample.pdf"], "pages": [1]}', '"file" must be a non-empty string'),
    ('{"question": "q", "file": "sample.pdf", "pages": 1}', '"pages" must be a list of page numbers'),
    ('{"question": "q", "file": "sample.pdf", "pages": []}', '"pages" must be a list of page numbers'),
    ('{"question": "q", "file": "sample.pdf", "pages": [0]}', '"pages" must be a list of page numbers'),
    ('{"question": "q", "file": "sample.pdf", "pages": ["1"]}', '"pages" must be a list of page numbers'),
    ('{"question": "q", "file": "sample.pdf", "pages": [1.5]}', '"pages" must be a list of page numbers'),
    ('{"question": "q", "file": "sample.pdf", "pages": [true]}', '"pages" must be a list of page numbers'),
])
def test_a_line_of_the_wrong_shape_is_named(tmp_path, capsys, line, problem):
    code, out, err = _run(tmp_path, capsys, [json.dumps(GOOD), "", line])
    assert code == 2 and out == ""
    assert f"q.jsonl:3: {problem}" in err   # blank lines are skipped but still counted


def test_every_bad_line_is_reported_in_one_run(tmp_path, capsys):
    code, _, err = _run(tmp_path, capsys, ["not json", json.dumps(GOOD), '{"question": "q", "file": "a.pdf"}'])
    assert code == 2
    assert "q.jsonl:1: not valid JSON" in err and 'q.jsonl:3: missing "pages"' in err


def test_extra_keys_are_ignored(tmp_path, capsys):
    line = json.dumps({**GOOD, "kind": "exact", "answer": "with ATP", "evidence": {"1": "The Calvin cycle"}})
    code, out, _ = _run(tmp_path, capsys, [line], ("--k", "1"))
    assert code == 0 and out.splitlines()[2].split("|")[2].strip() == "1.000"


def test_a_question_file_saved_with_a_byte_order_mark_is_read(tmp_path, capsys):
    (tmp_path / "q.jsonl").write_text(json.dumps(GOOD) + "\n", encoding="utf-8-sig")   # what Notepad writes
    code, out, _ = _run(tmp_path, capsys, None, ("--k", "1"))
    assert code == 0 and out.splitlines()[2].split("|")[2].strip() == "1.000"


def test_missing_question_file(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys)
    assert code == 2 and out == ""
    assert "error:" in err and "q.jsonl" in err and "not found" in err


def test_question_file_that_is_a_folder(tmp_path, capsys):
    (tmp_path / "q.jsonl").mkdir()
    code, _, err = _run(tmp_path, capsys)
    assert code == 2 and "error:" in err and "q.jsonl" in err


def test_question_file_that_is_not_utf8(tmp_path, capsys):
    (tmp_path / "q.jsonl").write_bytes(json.dumps(GOOD).encode() + b"\n\xff\xfe\n")
    code, _, err = _run(tmp_path, capsys)
    assert code == 2 and "not UTF-8" in err


@pytest.mark.parametrize("lines", [[], ["", "   "]])
def test_question_file_with_no_questions(tmp_path, capsys, lines):
    code, out, err = _run(tmp_path, capsys, lines)
    assert code == 2 and out == ""
    assert "no questions" in err


def test_missing_pdf_folder(tmp_path, capsys):
    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps(GOOD) + "\n", encoding="utf-8")
    assert evaluate.main([str(tmp_path / "nowhere"), str(questions), "--retrievers", "bm25"]) == 2
    err = capsys.readouterr().err
    assert "nowhere" in err and "not a folder" in err


def test_no_usable_pdf_is_an_error_not_a_table_of_zeros(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys, [json.dumps({**GOOD, "file": "gone.pdf"})])
    assert code == 2 and out == ""
    assert "gone.pdf not found" in err and "none of the PDFs" in err


def test_a_file_that_is_not_a_pdf_counts_as_not_found(tmp_path, capsys):
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "broken.pdf").write_bytes(b"this is not a PDF")
    lines = [json.dumps(GOOD), json.dumps({**GOOD, "file": "broken.pdf"})]
    code, out, err = _run(tmp_path, capsys, lines, ("--k", "1"))
    assert code == 0
    assert "broken.pdf cannot be read" in err and "Traceback" not in err
    assert out.splitlines()[2].split("|")[2].strip() == "0.500"


def test_a_page_past_the_end_of_the_pdf_is_warned_about(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys, [json.dumps(GOOD), json.dumps({**GOOD, "pages": [2, 9]})], ("--k", "3"))
    assert code == 0 and out
    assert "q.jsonl:2: page 9 is past the end of sample.pdf (2 pages)" in err
    assert "q.jsonl:1" not in err


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "ten"])
def test_k_must_be_a_positive_whole_number(tmp_path, capsys, value):
    with pytest.raises(SystemExit) as exit_:
        _run(tmp_path, capsys, [json.dumps(GOOD)], ("--k", "3", value))
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "argument --k" in err and "whole number of 1 or more" in err


def test_json_path_in_a_missing_folder_is_refused_before_any_work(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys, [json.dumps(GOOD)], ("--json", str(tmp_path / "nowhere" / "out.json")))
    assert code == 2 and out == ""   # no table: it stopped before running a retriever
    assert "--json" in err and "nowhere" in err


def test_json_path_that_is_a_folder_is_refused(tmp_path, capsys):
    code, out, err = _run(tmp_path, capsys, [json.dumps(GOOD)], ("--json", str(tmp_path)))
    assert code == 2 and out == "" and "--json" in err


# --- library scope ---------------------------------------------------------------------------------------------

def _index(*texts: str) -> evaluate.Index:
    return evaluate.Index([make_chunk(n, t, page=n) for n, t in enumerate(texts, start=1)])


def test_library_search_keeps_three_hits_per_pdf_and_puts_the_best_pdf_first():
    indexes = {
        "a.pdf": _index("Rockets are loud.", "Rockets are fast.", "Rockets are tall.", "Rockets are hot."),
        "b.pdf": _index("Rockets burn fuel to reach orbit.", "Plants need light."),
        "c.pdf": _index("Plants need water."),
    }
    hits = evaluate.search_library(indexes, "rockets orbit", None)
    files = [file for file, _ in hits]
    assert files == ["b.pdf", "a.pdf", "a.pdf", "a.pdf"]   # b covers both query words; c has no match at all
    assert hits[0][1].chunk.text == "Rockets burn fuel to reach orbit."


def test_library_search_shows_ten_pdfs_at_most():
    indexes = {f"{n:02}.pdf": _index("Rockets reach orbit.") for n in range(12)}
    hits = evaluate.search_library(indexes, "rockets", None)
    assert [file for file, _ in hits] == [f"{n:02}.pdf" for n in range(10)]   # ties keep file-name order


def test_library_search_reranks_each_pdf_and_orders_ties_by_the_rerankers_score():
    indexes = {"a.pdf": _index("Rockets burn fuel."), "b.pdf": _index("Rockets reach orbit.")}
    assert [f for f, _ in evaluate.search_library(indexes, "rockets", None)] == ["a.pdf", "b.pdf"]
    assert [f for f, _ in evaluate.search_library(indexes, "rockets", FakeReranker("orbit"))] == ["b.pdf", "a.pdf"]


def _library_setup(tmp_path):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "full.pdf").write_bytes(make_pdf([["Rockets burn fuel to reach orbit."]]))
    (folder / "partial.pdf").write_bytes(make_pdf([["Rockets are loud."], ["Plants need light and water."]]))
    rows = [
        # the other PDF answers "rockets orbit" better, and its hit is on page 1 too: only the right file counts
        {"question": "rockets orbit", "file": "partial.pdf", "pages": [1]},
        {"question": "rockets orbit", "file": "full.pdf", "pages": [1]},
        {"question": "plants light", "file": "partial.pdf", "pages": [2]},
    ]
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return folder, questions


def _ranks(tmp_path, capsys, *args: str) -> tuple[dict, list]:
    folder, questions = _library_setup(tmp_path)
    out = tmp_path / "out.json"
    assert evaluate.main([str(folder), str(questions), "--k", "1", "3", "--retrievers", "bm25", "--json", str(out),
                          *args]) == 0
    capsys.readouterr()
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    return result, [r["rank"] for r in result["ranks"]]


def test_one_pdf_scope_is_the_default_and_searches_only_the_questions_pdf(tmp_path, capsys):
    result, ranks = _ranks(tmp_path, capsys)
    assert result["scope"] == "doc"
    assert ranks == [1, 1, 1]


def test_library_scope_ranks_the_answer_among_every_pdfs_hits(tmp_path, capsys):
    result, ranks = _ranks(tmp_path, capsys, "--scope", "library")
    assert result["scope"] == "library"
    assert ranks == [2, 1, 1]   # question 1: the other PDF's hit is listed first
    assert result["recall@1"] == pytest.approx(2 / 3) and result["recall@3"] == 1.0


def test_library_scope_searches_the_other_pdfs_for_a_question_whose_pdf_is_missing(tmp_path, capsys):
    folder, questions = _library_setup(tmp_path)
    (folder / "partial.pdf").unlink()
    out = tmp_path / "out.json"
    assert evaluate.main([str(folder), str(questions), "--retrievers", "bm25", "--scope", "library",
                          "--json", str(out)]) == 0
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    assert [r["rank"] for r in result["ranks"]] == [None, 1, None]


# --- counting pages instead of passages -----------------------------------------------------------------------

def test_one_per_page_keeps_the_first_hit_of_each_page_in_order():
    hits = [hit(3), hit(3), hit(1), hit(3), hit(2), hit(1)]
    assert [h.chunk.page for h in evaluate.one_per_page(hits)] == [3, 1, 2]
    assert evaluate.one_per_page(hits)[0] is hits[0]
    assert evaluate.one_per_page([]) == []


def _two_pages_index() -> evaluate.Index:
    # three passages about rockets on page 1, and the one that also mentions orbit on page 2
    return evaluate.Index([make_chunk(1, "Rockets orbit rockets orbit.", page=1), make_chunk(2, "Rockets orbit.", 1),
                           make_chunk(3, "Rockets and an orbit.", page=1), make_chunk(4, "The orbit decays.", page=2)])


def test_page_unit_ranks_the_answer_among_distinct_pages():
    index = _two_pages_index()
    passages = evaluate._search(index, "rockets orbit", 10, None)
    assert [h.chunk.page for h in passages] == [1, 1, 1, 2] and evaluate.rank_of(passages, [2]) == 4
    pages = evaluate._search(index, "rockets orbit", 10, None, unit="page")
    assert [h.chunk.page for h in pages] == [1, 2] and evaluate.rank_of(pages, [2]) == 2


def test_page_unit_reads_past_k_passages_to_fill_k_pages():
    index = _two_pages_index()
    assert [h.chunk.page for h in evaluate._search(index, "rockets orbit", 2, None)] == [1, 1]
    assert [h.chunk.page for h in evaluate._search(index, "rockets orbit", 2, None, unit="page")] == [1, 2]
    assert [h.chunk.page for h in evaluate._search(index, "rockets orbit", 1, None, unit="page")] == [1]


def test_page_unit_reranks_the_passages_before_counting_pages():
    index = _two_pages_index()
    pages = evaluate._search(index, "rockets orbit", 2, FakeReranker("decays"), unit="page")
    assert [h.chunk.page for h in pages] == [2, 1]


def test_library_search_in_page_unit_keeps_three_pages_per_pdf():
    many = evaluate.Index([make_chunk(n, "Rockets reach orbit.", page=1 + n // 2) for n in range(10)])
    hits = evaluate.search_library({"a.pdf": many}, "rockets", None, unit="page")
    assert [h.chunk.page for _, h in hits] == [1, 2, 3]
    assert [h.chunk.page for _, h in evaluate.search_library({"a.pdf": many}, "rockets", None)] == [1, 1, 2]


def test_unit_is_passage_by_default_and_recorded(tmp_path, capsys):
    result, _ = _ranks(tmp_path, capsys)
    assert result["unit"] == "passage"


def test_page_unit_is_recorded(tmp_path, capsys):
    result, ranks = _ranks(tmp_path, capsys, "--unit", "page")
    assert result["unit"] == "page" and ranks == [1, 1, 1]


def _rockets(word: str) -> str:
    return " ".join([f"Rockets burn {word} fuel to reach a stable orbit around the planet."] * 5)


def _three_passages_then_the_answer(tmp_path):
    """One PDF: page 1 holds three passages that match "rockets orbit" best, page 2 the passage asked for."""
    folder = tmp_path / "pdfs"
    folder.mkdir()
    pages = [[_rockets("liquid"), _rockets("solid"), _rockets("hybrid")],
             ["The orbit decays slowly as thin air drags on the rockets."]]
    (folder / "rockets.pdf").write_bytes(make_pdf(pages))
    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps({"question": "rockets orbit", "file": "rockets.pdf", "pages": [2]}) + "\n",
                         encoding="utf-8")
    return folder, questions


def _one(tmp_path, capsys, *args: str) -> dict:
    folder, questions = _three_passages_then_the_answer(tmp_path)
    out = tmp_path / "out.json"
    assert evaluate.main([str(folder), str(questions), "--json", str(out), *args]) == 0
    capsys.readouterr()
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    return result


@pytest.mark.parametrize("unit, rank", [("passage", 4), ("page", 2)])
def test_the_unit_decides_the_rank_in_one_pdf(tmp_path, capsys, unit, rank):
    result = _one(tmp_path, capsys, "--retrievers", "bm25", "--unit", unit)
    assert result["ranks"][0]["rank"] == rank and result["chunks"] == 4


@pytest.mark.parametrize("unit, rank", [("passage", None), ("page", 2)])   # a PDF lists three hits: all page 1's
def test_the_unit_decides_the_rank_across_the_library(tmp_path, capsys, unit, rank):
    result = _one(tmp_path, capsys, "--retrievers", "bm25", "--scope", "library", "--unit", unit)
    assert result["ranks"][0]["rank"] == rank


# --- the visual page retriever ----------------------------------------------------------------------------------

@pytest.fixture
def page_encoder(monkeypatch) -> FakePageEncoder:
    encoder = FakePageEncoder()
    monkeypatch.setattr(evaluate, "get_page_encoder", lambda: encoder)
    return encoder


def test_colqwen_runs_only_when_named(tmp_path, capsys, page_encoder):
    folder, questions = _setup(tmp_path)
    assert evaluate.main([str(folder), str(questions), "--k", "1"]) == 0
    captured = capsys.readouterr()
    assert "colqwen" not in captured.out and "colqwen" not in captured.err
    assert page_encoder.pages_embedded == 0


def test_colqwen_without_its_model_is_skipped_with_a_message(tmp_path, capsys):
    folder, questions = _setup(tmp_path)
    assert evaluate.main([str(folder), str(questions), "--retrievers", "bm25", "colqwen"]) == 0
    captured = capsys.readouterr()
    assert "colqwen skipped: no page encoder" in captured.err and "--extra visual" in captured.err
    assert [r.split("|")[1].strip() for r in captured.out.splitlines()[2:]] == ["bm25"]


def test_colqwen_ranks_pages_end_to_end(tmp_path, capsys, page_encoder):
    folder, questions = _setup(tmp_path)
    out = tmp_path / "out.json"
    args = [str(folder), str(questions), "--k", "1", "3", "--retrievers", "colqwen", "--unit", "page",
            "--json", str(out)]
    assert evaluate.main(args) == 0
    row = capsys.readouterr().out.splitlines()[2].split("|")
    assert row[1].strip() == "colqwen" and row[2].strip() == "1.000"
    assert row[-3].strip() == "2"            # it indexes pages, not passages: two of them
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    assert [r["rank"] for r in result["ranks"]] == [1, 1]
    assert result["chunks"] == 2 and result["embedding_bytes"] == 2 * 3 * 2 * 4
    assert page_encoder.pages_embedded == 2


def test_colqwen_counts_pages_where_a_text_retriever_counts_passages(tmp_path, capsys, page_encoder):
    assert _one(tmp_path, capsys, "--retrievers", "colqwen")["chunks"] == 2   # the same PDF is four passages


def test_colqwen_keeps_its_page_vectors_in_the_cache_folder(tmp_path, capsys, page_encoder, monkeypatch):
    monkeypatch.setattr(evaluate.settings, "visual_cache", tmp_path / "cache")
    folder, questions = _setup(tmp_path)
    for _ in range(2):
        assert evaluate.main([str(folder), str(questions), "--retrievers", "colqwen"]) == 0
    assert page_encoder.pages_embedded == 2 and len(list((tmp_path / "cache").iterdir())) == 1


def test_colqwen_orders_a_librarys_pdfs_by_their_best_page(tmp_path, capsys, page_encoder):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "a.pdf").write_bytes(make_pdf())    # the fake encoder sees pages 1 and 2: plants, then optimisers
    (folder / "b.pdf").write_bytes(make_pdf())    # ... and pages 3 and 4, the same again
    rows = [{"question": "gradient descent", "file": "b.pdf", "pages": [2]},
            {"question": "gradient descent", "file": "a.pdf", "pages": [1]}]
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    assert evaluate.main([str(folder), str(questions), "--retrievers", "colqwen", "--scope", "library",
                          "--json", str(out)]) == 0
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    # the list is a.pdf's page 2, a.pdf's page 1, b.pdf's page 2, b.pdf's page 1: equal best pages keep file order
    assert [r["rank"] for r in result["ranks"]] == [3, 2]
