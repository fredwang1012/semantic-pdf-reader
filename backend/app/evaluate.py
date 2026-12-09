"""Retrieval eval harness: recall@k, MRR, latency and index size per retriever over a hand-labelled question set.

Run: python -m app.evaluate <pdf folder> <questions.jsonl> [--k 1 3 5 10] [--retrievers bm25 hybrid hybrid+rerank]
     [--scope doc|library] [--json out.json]
Everything is built in memory; nothing is written to the library's data folder.

--scope doc (the default) searches only the PDF a question names, like "This PDF" in the reader. --scope library
searches every PDF the question file names and ranks the answer among all their hits, like "All PDFs".

A mistake in the input (a bad line in the question file, a missing folder, --k 0) is reported as a message and exit
code 2, not a traceback.
"""
import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .chunks import Chunk, make_chunks
from .config import settings
from .embedder import get_embedder
from .pdftext import extract
from .reranker import get_reranker
from .retrieval import K_PER_DOC, MAX_DOCS, Hit, Index, Reranker, document_order

DEFAULT_KS = [1, 3, 5, 10]


# --- metrics (pure) ---------------------------------------------------------------------------------------------

def _touches(hit: Hit, pages: set[int]) -> bool:
    return bool({int(r[0]) for r in hit.chunk.rects} & pages)


def rank_of(hits: list[Hit], pages: list[int]) -> int | None:
    """1-based position of the first hit that touches one of `pages` (any page in its rects); None if none does."""
    wanted = set(pages)
    return next((n for n, hit in enumerate(hits, start=1) if _touches(hit, wanted)), None)


def rank_in_library(hits: list[tuple[str, Hit]], file: str, pages: list[int]) -> int | None:
    """The same for a library-wide list of (file, hit): the hit must also come from `file`, since every PDF has a
    page 1."""
    wanted = set(pages)
    return next((n for n, (f, hit) in enumerate(hits, start=1) if f == file and _touches(hit, wanted)), None)


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    """Mean reciprocal rank; a question that was not found contributes 0."""
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = -(-len(ordered) * q // 100)  # ceil
    return ordered[int(max(1, min(len(ordered), rank))) - 1]


# --- retrievers -------------------------------------------------------------------------------------------------

class Unavailable(Exception):
    """A retriever that cannot run in this environment."""


Builder = Callable[[list[Chunk]], Index]
Retriever = tuple[Builder, Reranker | None]   # a per-document index builder, and the reranker for its hits if any


def _bm25() -> Builder:
    return lambda chunks: Index(chunks)


def _hybrid() -> Builder:
    embedder = get_embedder()
    if embedder is None:
        raise Unavailable("no embedder (embeddings are off or sentence-transformers is not installed; "
                          "uv sync --extra embed)")
    return lambda chunks: Index(chunks, embedder.embed_passages([c.text for c in chunks]) if chunks else None, embedder)


def _plain(first_stage: Callable[[], Builder]) -> Callable[[], Retriever]:
    return lambda: (first_stage(), None)


def _reranked(first_stage: Callable[[], Builder]) -> Callable[[], Retriever]:
    """The first stage followed by the cross-encoder reranker."""
    def factory() -> Retriever:
        reranker = get_reranker()
        if reranker is None:
            raise Unavailable("no reranker (RERANK is off or sentence-transformers is not installed; set RERANK=auto "
                              "and uv sync --extra embed)")
        return first_stage(), reranker
    return factory


# Name -> factory returning a retriever (or raising Unavailable). A visual retriever plugs in here.
RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    "bm25": _plain(_bm25), "hybrid": _plain(_hybrid),
    "bm25+rerank": _reranked(_bm25), "hybrid+rerank": _reranked(_hybrid),
}


# --- running ----------------------------------------------------------------------------------------------------

@dataclass
class Result:
    name: str
    ks: list[int]
    ranks: list[int | None]
    latencies_ms: list[float]
    build_s: float
    chunk_count: int
    embedding_bytes: int

    def summary(self) -> dict:
        top = max(self.ks)
        return {
            "retriever": self.name,
            **{f"recall@{k}": recall_at_k(self.ranks, k) for k in self.ks},
            "mrr": mrr([r if r is not None and r <= top else None for r in self.ranks]),
            "latency_median_ms": statistics.median(self.latencies_ms) if self.latencies_ms else 0.0,
            "latency_p95_ms": percentile(self.latencies_ms, 95),
            "build_s": self.build_s,
            "chunks": self.chunk_count,
            "embedding_bytes": self.embedding_bytes,
        }


class InputError(Exception):
    """A mistake in what the eval was given. It is shown as a message; one problem per line."""


@dataclass(frozen=True)
class Question:
    line: int   # in the question file, for messages
    question: str
    file: str
    pages: list[int]


def _problem(row: object) -> str | None:
    """What is wrong with one parsed line of the question file; None when it can be used."""
    if not isinstance(row, dict):
        return 'expected an object like {"question": "...", "file": "a.pdf", "pages": [3]}'
    missing = [key for key in ("question", "file", "pages") if key not in row]
    if missing:
        return "missing " + ", ".join(f'"{key}"' for key in missing)
    for key in ("question", "file"):
        if not isinstance(row[key], str) or not row[key].strip():
            return f'"{key}" must be a non-empty string'
    pages = row["pages"]
    if not (isinstance(pages, list) and pages and all(type(p) is int and p >= 1 for p in pages)):  # type(): not True
        return '"pages" must be a list of page numbers counted from 1, such as [3, 4]'
    return None


def load_questions(path: Path) -> list[Question]:
    """The questions of a JSONL file. Keys other than question, file and pages are ignored. Raises InputError naming
    every line that cannot be used, so a hand-written file is fixed in one pass."""
    try:
        text = path.read_text(encoding="utf-8-sig")  # -sig: Notepad starts a UTF-8 file with a byte order mark
    except FileNotFoundError:
        raise InputError(f"question file {path} not found") from None
    except UnicodeDecodeError:
        raise InputError(f"question file {path} is not UTF-8 text") from None
    except OSError as e:  # e.g. it is a folder
        raise InputError(f"cannot read question file {path}: {e.strerror or e}") from None
    questions: list[Question] = []
    problems: list[str] = []
    for n, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"{path}:{n}: not valid JSON ({e.msg}, column {e.colno})")
            continue
        problem = _problem(row)
        if problem:
            problems.append(f"{path}:{n}: {problem}")
        else:
            questions.append(Question(n, row["question"], row["file"], row["pages"]))
    if problems:
        raise InputError("\n".join(problems))
    if not questions:
        raise InputError(f"{path} has no questions")
    return questions


def load_chunks(folder: Path, files: set[str]) -> tuple[dict[str, list[Chunk]], dict[str, int]]:
    """(chunks, page count) per PDF that exists, opens and has a text layer; the others are warned about and skipped."""
    chunks_by_file: dict[str, list[Chunk]] = {}
    page_counts: dict[str, int] = {}
    for name in sorted(files):
        pdf = folder / name
        if not pdf.is_file():
            print(f"warning: {name} not found in {folder}; its questions count as not found", file=sys.stderr)
            continue
        try:
            blocks, sizes = extract(str(pdf))
        except (RuntimeError, ValueError, OSError) as e:  # not a PDF, damaged, or password-protected
            reason = (str(e).splitlines() or [type(e).__name__])[0]
            print(f"warning: {name} cannot be read ({reason}); its questions count as not found", file=sys.stderr)
            continue
        chunks = make_chunks(blocks)
        if not chunks:
            print(f"warning: {name} has no text layer; its questions count as not found", file=sys.stderr)
            continue
        chunks_by_file[name] = chunks
        page_counts[name] = len(sizes)
    return chunks_by_file, page_counts


def _search(index: Index, query: str, k: int, reranker: Reranker | None) -> list[Hit]:
    if reranker is None:
        return index.search(query, k)
    return index.reranked(query, k, reranker, settings.rerank_depth)


def search_library(indexes: dict[str, Index], query: str, reranker: Reranker | None) -> list[tuple[str, Hit]]:
    """What a library-wide search of these PDFs lists, top to bottom, as (file, hit).

    The rule is the reader's (Library.search_all): each PDF's top K_PER_DOC hits, PDFs with none left out, the best
    MAX_DOCS PDFs in retrieval.document_order. PDFs that tie stay in the order of `indexes` (the reader lists the newest
    first, which an eval has no equivalent of).
    """
    best_first = document_order(query)
    groups = [(file, hits) for file, index in indexes.items() if (hits := _search(index, query, K_PER_DOC, reranker))]
    groups.sort(key=lambda g: best_first(g[1]), reverse=True)
    return [(file, hit) for file, hits in groups[:MAX_DOCS] for hit in hits]


def run_retriever(name: str, retriever: Retriever, chunks_by_file: dict[str, list[Chunk]], questions: list[Question],
                  ks: list[int], scope: str = "doc") -> Result:
    """Ask every question and record where its answer ranked. In "doc" scope only the question's own PDF is searched,
    for max(ks) hits; in "library" scope all of them are, and the rank is the position in the whole list."""
    builder, reranker = retriever
    start = time.perf_counter()
    indexes = {f: builder(chunks) for f, chunks in chunks_by_file.items()}
    build_s = time.perf_counter() - start
    ranks: list[int | None] = []
    latencies: list[float] = []
    for q in questions:
        index = indexes.get(q.file)
        if scope == "doc" and index is None:
            ranks.append(None)
            continue
        t = time.perf_counter()
        if scope == "doc":
            rank = rank_of(_search(index, q.question, max(ks), reranker), q.pages)
        else:
            rank = rank_in_library(search_library(indexes, q.question, reranker), q.file, q.pages)
        latencies.append((time.perf_counter() - t) * 1000)
        ranks.append(rank)
    embedding_bytes = sum(ix.embeddings.nbytes for ix in indexes.values() if ix.embeddings is not None)
    return Result(name, ks, ranks, latencies, build_s, sum(len(c) for c in chunks_by_file.values()), embedding_bytes)


def markdown_table(results: list[Result]) -> str:
    ks = results[0].ks
    head = ["Retriever", *[f"R@{k}" for k in ks], "MRR", "Median ms", "p95 ms", "Build s", "Chunks", "Embedding bytes"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for r in results:
        s = r.summary()
        row = [r.name, *[f"{s[f'recall@{k}']:.3f}" for k in ks], f"{s['mrr']:.3f}", f"{s['latency_median_ms']:.2f}",
               f"{s['latency_p95_ms']:.2f}", f"{s['build_s']:.2f}", str(s["chunks"]), str(s["embedding_bytes"])]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of 1 or more")
    return value


def _run(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    if not args.folder.is_dir():
        raise InputError(f"{args.folder} is not a folder")
    if args.json is not None:  # checked now, not after minutes of embedding
        if args.json.is_dir():
            raise InputError(f"--json {args.json} is a folder; give a file name")
        if not args.json.parent.is_dir():
            raise InputError(f"--json {args.json}: the folder {args.json.parent} does not exist")
    chunks_by_file, page_counts = load_chunks(args.folder, {q.file for q in questions})
    if not chunks_by_file:
        raise InputError(f"none of the PDFs named in {args.questions} could be read from {args.folder}")
    for q in questions:
        count = page_counts.get(q.file)
        for page in q.pages:
            if count is not None and page > count:
                print(f"warning: {args.questions}:{q.line}: page {page} is past the end of {q.file} "
                      f"({count} {'page' if count == 1 else 'pages'})", file=sys.stderr)

    results: list[Result] = []
    for name in args.retrievers:
        try:
            retriever = RETRIEVERS[name]()
        except Unavailable as e:
            print(f"warning: {name} skipped: {e}", file=sys.stderr)
            continue
        results.append(run_retriever(name, retriever, chunks_by_file, questions, sorted(set(args.k)), args.scope))
    if not results:
        print("error: no retriever ran", file=sys.stderr)
        return 1

    print(markdown_table(results))
    if args.json:
        payload = [{"scope": args.scope, **r.summary(),
                    "ranks": [{"question": q.question, "rank": rk} for q, rk in zip(questions, r.ranks)]}
                   for r in results]
        try:
            args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as e:
            print(f"error: could not write --json {args.json}: {e.strerror or e}", file=sys.stderr)
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.evaluate", description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path, help="folder holding the PDFs")
    ap.add_argument("questions", type=Path, help="JSONL: {question, file, pages}")
    ap.add_argument("--k", type=_positive_int, nargs="+", default=DEFAULT_KS, metavar="K",
                    help="report recall at these ranks (default: 1 3 5 10)")
    ap.add_argument("--retrievers", nargs="+", default=list(RETRIEVERS), choices=list(RETRIEVERS))
    ap.add_argument("--scope", choices=["doc", "library"], default="doc",
                    help="doc: search only the PDF each question names (default). library: search every PDF the "
                         "questions name and rank the answer among all their hits "
                         f"({K_PER_DOC} per PDF, {MAX_DOCS} PDFs at most)")
    ap.add_argument("--json", type=Path, help="write raw numbers and per-question ranks here")
    args = ap.parse_args(argv)
    try:
        return _run(args)
    except InputError as e:
        for line in str(e).splitlines():
            print(f"error: {line}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
