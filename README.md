# Semantic PDF Reader

[![CI](https://github.com/fredwang1012/semantic-pdf-reader/actions/workflows/ci.yml/badge.svg)](https://github.com/fredwang1012/semantic-pdf-reader/actions/workflows/ci.yml)

A PDF reader where you search by meaning instead of exact words. Upload a PDF, type a question, and the reader jumps
to the page that answers it and highlights the passage. Search runs inside one document or across your whole library.
Everything runs locally; nothing leaves your machine.

![The reader with a question in the search box, three results in the sidebar, and the matching passage highlighted on the PDF page](docs/screenshot.png)

## Features

- **Jump to the passage.** A result opens the page and draws a highlight over the matching lines in the pdf.js view.
- **Hybrid search.** BM25 keyword scoring, plus multilingual-e5 embeddings when the `embed` extra is installed.
  Paraphrased questions and questions in another language still find the right page. An optional cross-encoder
  reranker re-scores the top candidates.
- **Library-wide search.** Results are grouped by document, with the documents that cover the most query terms first.
  It shows up to 3 passages from each of the 10 best documents; searching one PDF shows up to 10 passages.
- **A reader, not only a result list.** Zoom in and out, jump to a page by number, and select and copy text from the
  page. A page that cannot be drawn says so and offers to try again.
- **Scanned PDFs are rejected** at upload with a clear message, since there is no text layer to search.

## Quick start

Prerequisites: Python 3.12 with [uv](https://docs.astral.sh/uv/), and Node 20.19+ or 22.12+ (Vite 8 requirement).

```bash
cd backend && py -3.12 -m uv sync       # or plain: uv sync
# optional, for hybrid search (a large PyTorch download): py -3.12 -m uv sync --extra embed
# the first run then also downloads the embedding model (about 470 MB)
cd ../frontend && npm install && npm run build
cd ../backend && py -3.12 -m uv run uvicorn app.main:app --port 8000
```

Open **http://localhost:8000**. The backend serves the built frontend and the API on the same port. For hot reload,
also run `cd frontend && npm run dev` and open http://localhost:5173 (Vite proxies `/api` to port 8000; set
`READER_API` for another backend URL).

Port 8000 serves the last build in `frontend/dist`, not the source. After changing anything under `frontend/src`, run
`npm run build` again or the change will not show there.

Settings come from the environment or a `.env` file at the repo root; see [.env.example](.env.example). They are
`EMBED` (`auto` or `off`), `RERANK` (`off` or `auto`; off by default), `RERANK_MODEL`, `RERANK_DEPTH`,
`DATA_DIR`, `MAX_UPLOAD_MB` and `CORS_ORIGINS`, plus `VISUAL_MODEL`, `VISUAL_4BIT` and `VISUAL_CACHE` for the eval's
visual retriever. `GET /api/health` reports whether search is running as `hybrid` or `bm25`, and whether reranking
is on.

## How it works

1. **Extraction.** PyMuPDF reads each page's text as lines, each with its bounding box.
2. **Chunks.** Lines are grouped into chunks of about 600 characters. A chunk closes at a page break once it holds 250
   characters, so a chunk has a page to jump to.
3. **Index.** Each chunk is scored with BM25Plus, scaled by the document's highest score. In hybrid mode each chunk
   also gets a cosine similarity against the query embedding, added with weight 0.6. Without embeddings, a chunk must
   share at least one query word that is not a stopword (such as "the") to count as a hit.
4. **Rerank (optional).** With `RERANK=auto`, a cross-encoder (`RERANK_MODEL`) re-scores the top `RERANK_DEPTH` hits
   of step 3 and results follow its scores. It only sees those hits, so the BM25 term rule still holds.
5. **Highlights.** A hit carries `[page, x0, y0, x1, y1]` rectangles in PDF points, measured on the page as displayed
   (after its `/Rotate`, from the top-left of its CropBox). The viewer scales them by the page zoom and draws them over
   the pdf.js canvas.

Each PDF is stored in its own folder under `data/docs/`, named by the file's hash, so uploading the same file twice
reuses the existing entry. A library search ranks documents by how many query terms they cover, then by score. With
reranking on, each document reranks its own hits; a cross-encoder scores each passage on its own, so these scores can
be compared across documents.

```
backend/    FastAPI app (app/), tests, eval harness (eval/)
frontend/   React + Vite + pdf.js app (src/), tests
data/       uploaded PDFs and indexes (gitignored)
```

## Evaluating retrieval

`backend/app/evaluate.py` compares BM25 and hybrid retrieval, each with or without the reranker, and a visual
retriever that searches pages as pictures, on a hand-labelled question set (recall@k and MRR, with latency
percentiles). Setup and commands are in [backend/eval/README.md](backend/eval/README.md).

### Results

30 hand-labelled questions over five robot-learning papers (78 pages, 564 passages). 15 questions use the paper's own
terms; 15 are paraphrased so they share few words with the answer. R@k is the share of questions whose answer page is
in the top k results, and MRR is the mean of 1/rank. Run on 2026-12-09 on a laptop CPU, so the timings only compare
the rows with each other. Every rank is in [backend/eval/results.json](backend/eval/results.json).

Searching one PDF at a time ("This PDF"):

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR | Median query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.533 | 0.800 | 0.867 | 0.967 | 0.684 | 1 ms |
| hybrid | 0.600 | 0.767 | 0.867 | 0.967 | 0.708 | 30 ms |
| bm25+rerank | 0.633 | 0.833 | 0.933 | 0.967 | 0.748 | 2.8 s |
| hybrid+rerank | 0.667 | 0.800 | 0.867 | 0.967 | 0.748 | 2.8 s |

Searching all five PDFs at once ("All PDFs"), where the right PDF has to be picked as well:

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR | Median query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.433 | 0.600 | 0.667 | 0.767 | 0.540 | 5 ms |
| hybrid | 0.567 | 0.667 | 0.700 | 0.733 | 0.619 | 138 ms |
| bm25+rerank | 0.600 | 0.700 | 0.767 | 0.800 | 0.665 | 12.3 s |
| hybrid+rerank | 0.600 | 0.667 | 0.700 | 0.767 | 0.645 | 34 s on one thread |

The answer as the first result, by kind of question (out of 15 each):

| Retriever | Exact terms, one PDF | Paraphrased, one PDF | Exact terms, all PDFs | Paraphrased, all PDFs |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 13 | 3 | 12 | 1 |
| hybrid | 13 | 5 | 13 | 4 |
| bm25+rerank | 13 | 6 | 13 | 5 |
| hybrid+rerank | 13 | 7 | 13 | 5 |

Where each approach wins and fails:

- **Keyword search is enough when the question uses the paper's words.** On the exact-term questions every retriever
  puts the answer first for 13 of 15 and in the top 5 for all 15 in one PDF. Embeddings and the reranker add nothing
  there, and BM25 answers in about a millisecond.
- **Keyword search fails on paraphrases, most of all across the library.** With few words in common it puts the
  answer first for 3 of 15 paraphrased questions in one PDF and 1 of 15 across five. Across the library it also has to
  pick the PDF by word overlap, and 6 of the 30 answers never reach the list.
- **Embeddings help on paraphrases.** Hybrid search raises first-result answers on paraphrased questions from 3 to 5
  in one PDF and from 1 to 4 across the library, for 30 to 140 ms a query. It costs 48 s to index these five papers,
  against 0.04 s for BM25, and it lost one exact-term question in the library that BM25 had second (the definition
  of a named baseline).
- **The reranker gives the best first result and is too slow on a CPU.** It adds 3 first-result answers to BM25 in
  one PDF and 5 across the library, which answers an open question of this project: it helps more at library scale.
  It takes 2.8 s a query in one PDF and 12 s across five, because it scores 30 passages in every PDF. Putting
  embeddings under it changes little: one more first-result answer in one PDF, none across the library. It also makes
  its own mistakes: it moved two answers that BM25 had first or second down to fifth and sixth, and it lost the one
  question whose answer is a number written as a formula.
- **No approach finds everything.** In one PDF every retriever misses exactly one question: BM25 and hybrid miss
  one, and the two reranked retrievers miss a different one.

What these numbers cannot say: one question is 3.3 points, so a gap of one or two questions between rows is not a
finding. The papers are five from one course week, in English. The questions and labels have one author and were
checked against the PDFs by that same author, not independently. `hybrid+rerank` over the library was run on one
thread, with the embeddings computed first and the reranker run on its own afterwards, to keep the load on the
laptop down. Its ranks are the ones the single command gives; its 34 s a query is not comparable with the other
rows, which used four threads.

### Text against pages as pictures

A third approach does no text extraction at all. `colqwen` renders each page to a picture and has a vision-language
model ([ColQwen2](https://huggingface.co/vidore/colqwen2-v1.0-hf)) turn it into 755 vectors; a question becomes one
vector per token, and a page scores the sum of each question vector's best match on it. It finds whole pages, so here
all three are counted in pages: a text retriever's list of passages is read as the list of distinct pages they are on
(`--unit page`), which is never worse for it than the passage counts above. Same 30 questions and five papers; run on
2026-12-09, `colqwen` on a laptop graphics card (RTX 3060, 6 GB) with the model loaded in 4-bit.

Searching one PDF at a time:

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.533 | 0.833 | 0.867 | 0.967 | 0.689 |
| hybrid | 0.600 | 0.800 | 0.867 | 1.000 | 0.719 |
| colqwen | 0.533 | 0.833 | 0.967 | 1.000 | 0.697 |

Searching all five PDFs at once:

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.433 | 0.600 | 0.667 | 0.800 | 0.546 |
| hybrid | 0.567 | 0.700 | 0.733 | 0.767 | 0.636 |
| colqwen | 0.467 | 0.667 | 0.733 | 0.800 | 0.578 |

The answer page as the first result, by kind of question (out of 15 each):

| Retriever | Exact terms, one PDF | Paraphrased, one PDF | Exact terms, all PDFs | Paraphrased, all PDFs |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 13 | 3 | 12 | 1 |
| hybrid | 13 | 5 | 13 | 4 |
| colqwen | 12 | 4 | 12 | 2 |

What it shows:

- **On these papers, looking at the page is about as good as reading it, not better.** The visual retriever puts
  the answer page first for 16 of 30 questions in one PDF (BM25 16, hybrid 18) and 14 of 30 across the library (BM25
  13, hybrid 17). All of those gaps are one to three questions.
- **It is the most dependable within a PDF.** The answer page is in its top five for 29 of 30 questions, against 26
  for both text retrievers, and it never fails to list it. One question that BM25 misses and hybrid has tenth, a
  number given in running text, it has third.
- **It reads exact terms off the page.** With no text layer to match words against, it still has every exact-term
  answer in its top three, in both scopes.
- **Paraphrases across the library stay hard.** It puts 2 of 15 first there, between BM25's 1 and hybrid's 4.
- **It costs the most.** The page vectors take 30 MB for 78 pages, against 0.9 MB of embeddings for hybrid and none
  for BM25. Embedding a page took about a second on the graphics card and a question about 85 ms, and the model is a
  4.4 GB download that needs a GPU.

What this comparison cannot say: these are born-digital papers with a clean text layer, and the questions were
written from their text. That is the case text retrieval handles best. Scanned pages, and answers that sit in a
figure or a chart, are where a visual retriever is expected to help, and this set has none. The model ran in 4-bit to
fit the card, which can cost some accuracy; the full-precision model was not run. The reranked retrievers were not
recounted in pages. And the limits above still hold: 30 questions, one author.

## Tests

```bash
cd backend  && py -3.12 -m uv run pytest -q && py -3.12 -m uv run ruff check
cd frontend && npm test && npm run typecheck && npm run lint
```

No test downloads a model or uses the network; embeddings and the reranker are faked. GitHub Actions runs the same
checks, plus the frontend build, on every push to `main` and every pull request.

## Limitations

- No OCR. A PDF without a text layer is rejected.
- Without the `embed` extra, search is keyword-based only.
- Scores are not calibrated across documents, so library search ranks documents by query-term coverage first.
- A library search lists 10 documents at most, with 3 passages each. In a larger library, a document outside the best
  10 is not shown, and a passage below its document's third is found only by searching that PDF on its own.
- Reranking scores up to `RERANK_DEPTH` (30) passages per document, so a library search with it slows down as the library grows.
- Highlights are upright boxes around each line, so text set at an angle other than a multiple of 90 degrees gets a
  box around its whole slant.

## Roadmap

- ~~Run the eval on the CSC2626 Week 5 papers and publish the numbers.~~ Done for text retrieval; see
  [Results](#results).
- ~~Compare against ColQwen visual retrieval.~~ Done; see
  [Text against pages as pictures](#text-against-pages-as-pictures).
- ~~Add a reranker.~~ Done as an opt-in stage (`RERANK=auto`), and measured in the eval.

## License

Copyright (c) 2026 Frederick Wang. All rights reserved. See [LICENSE](LICENSE).
