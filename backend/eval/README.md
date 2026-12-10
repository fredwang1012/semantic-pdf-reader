# Retrieval eval

Compares retrievers (BM25, hybrid BM25 + multilingual-e5, each with or without a cross-encoder reranker, and a visual
one that searches pages as pictures) on a hand-labelled question set.

## Build the question set

1. Put the PDFs in this folder (`backend/eval/`). PDFs here are gitignored. The set uses the CSC2626 Week 5 papers
   that are on arXiv, saved under these names (the arXiv PDF, latest version):

   | File | Paper | arXiv |
   | --- | --- | --- |
   | `npi.pdf` | Neural Programmer-Interpreters (Reed & de Freitas, 2015) | [1511.06279](https://arxiv.org/abs/1511.06279) |
   | `ntp.pdf` | Neural Task Programming (Xu et al., 2017) | [1710.01813](https://arxiv.org/abs/1710.01813) |
   | `taco.pdf` | TACO: Task Decomposition via Temporal Alignment for Control (Shiarlis et al., 2018) | [1803.01840](https://arxiv.org/abs/1803.01840) |
   | `gti.pdf` | GTI: Generalize Across Long-Horizon Tasks from Human Demonstrations (Mandlekar et al., 2020) | [2003.06085](https://arxiv.org/abs/2003.06085) |
   | `vpt.pdf` | Video PreTraining (VPT) (Baker et al., 2022) | [2206.11795](https://arxiv.org/abs/2206.11795) |

   The sixth Week 5 paper, the Motion Grammar (Dantam & Stilman), is not on arXiv and is left out.
2. Write `questions.jsonl` next to them, one JSON object per line, about 30 in total:

   ```json
   {"question": "...", "file": "npi.pdf", "pages": [3, 4]}
   ```

   `file` is the PDF's file name in this folder. `pages` are the 1-based pages that answer the question (any one
   counts). Check the page numbers by hand in a PDF viewer.
3. Mix two kinds of question: exact-term ones (acronyms, equation names, a method's name) where BM25 should do well,
   and paraphrased ones that share few words with the passage, where embeddings should help.
   `questions.example.jsonl` shows the format. A line may also carry `kind` (`exact` or `paraphrase`), `answer` and
   `evidence` (a quote from each labelled page, for checking the label); the eval ignores them.

## Run

From `backend/`:

```
py -3.12 -m uv run python -m app.evaluate eval eval/questions.jsonl --k 1 3 5 10 --retrievers bm25 hybrid --json eval/out.json
```

`hybrid` needs the embedding model (`py -3.12 -m uv sync --extra embed`, and the `EMBED` setting not `off`);
without it, it is skipped with a message and only BM25 is reported.

`bm25+rerank` and `hybrid+rerank` add the `RERANK_MODEL` cross-encoder over the first stage's top `RERANK_DEPTH` hits. They
need the same extra and `RERANK=auto` (off by default; the first run downloads the model). Without the reranker
they are skipped with a message. To compare with and without it, set `RERANK=auto` in `.env` and run:

```
py -3.12 -m uv run python -m app.evaluate eval eval/questions.jsonl --retrievers hybrid hybrid+rerank
```

The output is a Markdown table with recall@k, MRR, median and p95 query latency, index build time and index size
(chunk count, embedding bytes). A question whose PDF is missing, cannot be opened or has no text layer is reported as
a warning and counted as not found. So is a page number past the end of its PDF, which is a labelling mistake.

The numbers from the last full run are in the [main README](../../README.md#results), and every question's rank
is in `results.json` in this folder. The reranker runs load two models at once (about 2.5 GB of memory on top
of the rest) and take minutes on a CPU; run one retriever per command if memory is tight.

### One PDF or the whole library

By default each question is asked of its own PDF only, as "This PDF" does in the reader. Add `--scope library` to
measure "All PDFs" instead:

```
py -3.12 -m uv run python -m app.evaluate eval eval/questions.jsonl --scope library --retrievers bm25 hybrid
```

Every PDF the question file names is searched, and the list is put together the way the reader does it: each PDF's top
3 hits, the 10 best PDFs, a PDF ranked by how many of the query's words its best hit covers and then by that hit's
score. A question's rank is the position of its answer in that whole list, and only a hit from the right PDF counts.
The right PDF therefore has to come first for the answer to be in the top 3, and an answer below its PDF's third hit
is not found at all. Expect lower numbers than in the one-PDF scope: this scope also measures picking the right PDF.

The `--json` file records the scope with each retriever's numbers.

### When the input is wrong

A mistake in the input stops the run with a message and exit code 2 before anything is embedded:

- a line of the question file that is not valid JSON, or lacks `question`, `file` or `pages`, or has a `pages` that is
  not a list of page numbers counted from 1. Every such line is listed with its line number, so the file can be fixed
  in one pass;
- a question file or PDF folder that does not exist, a question file with no questions, or a folder holding none of
  the PDFs;
- `--k` values that are not whole numbers of 1 or more;
- a `--json` path in a folder that does not exist.

### Passages or pages

A text retriever lists passages, and several of them can be on one page. By default a question's rank is the position
of the first listed passage that is on an answer page. Add `--unit page` to count pages instead: the best 30 passages
are read as the list of distinct pages they start on, and the rank is the answer page's position in that list (so
three passages from page 2 ahead of the answer count once, not three times). A page-level rank is never worse than the
passage-level one. Use it to compare a text retriever with the visual one, which lists whole pages.

### Pages as pictures: the visual retriever

`colqwen` does no text extraction. It renders each page to a picture and has a vision-language model
([ColQwen2](https://huggingface.co/vidore/colqwen2-v1.0-hf)) turn it into a few hundred vectors; a question becomes
one vector per token, and a page scores the sum of each question vector's best match on it. It runs only when named:

```
py -3.12 -m uv run python -m app.evaluate eval eval/questions.jsonl --retrievers bm25 colqwen --unit page
```

What it needs:

- The `visual` extra (`py -3.12 -m uv sync --extra visual`) and, in practice, a GPU build of torch: the one this
  project locks is CPU-only on Windows. The numbers in the main README came from a separate environment with torch
  for CUDA 12.6, plus `bitsandbytes` and `accelerate` for the 4-bit option.
- The model: 4.4 GB, downloaded on first use. `VISUAL_MODEL` names it (default `vidore/colqwen2-v1.0-hf`) and can be a
  local folder.
- Graphics memory: about 4.5 GB as it is. `VISUAL_4BIT=1` loads it in 4-bit, which took 1.5 GB (1.7 GB while
  embedding a page) on a 6 GB laptop card, at some cost in accuracy that this set is too small to measure.
- `VISUAL_CACHE=<folder>` keeps each PDF's page vectors there, keyed by the file's contents, the model and the render
  resolution. Embedding a page takes about two seconds on that card; a second run reads the cache and only embeds the
  questions.

Run offline (`HF_HUB_OFFLINE=1`), newer versions of transformers also need `USE_HUB_KERNELS=NO`, or they stop when
they cannot fetch optional speed-ups.

Without the extra or the model, `colqwen` is skipped with a message, like the other optional retrievers.
