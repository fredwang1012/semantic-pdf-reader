# Retrieval eval

Compares retrievers (BM25, hybrid BM25 + multilingual-e5, each with or without a cross-encoder reranker, later a
visual one) on a hand-labelled question set.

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
(chunk count, embedding bytes). A question whose PDF is missing or has no text layer is reported as a warning and
counted as not found.
