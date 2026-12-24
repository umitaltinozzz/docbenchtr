<div align="center">

# DocBenchTR

### Which RAG method actually finds the right page?

An open benchmark of **21 retrieval methods** on **3,866 pages** of long, real-world Turkish PDFs.

  <a href="https://github.com/umitaltinozzz/docbenchtr/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/umitaltinozzz/docbenchtr/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://umitaltinozzz.github.io/docbenchtr/"><img alt="Live site" src="https://img.shields.io/badge/live_site-open-1d5fd0"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/code-MIT-0f2138"></a>
  <a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-1d5fd0"></a>

**[Explore the interactive results](https://umitaltinozzz.github.io/docbenchtr/en/)** &nbsp;|&nbsp; [Türkçe README](README.tr.md) &nbsp;|&nbsp; [RAG guide, 28 topics](https://umitaltinozzz.github.io/docbenchtr/rehber.html) &nbsp;|&nbsp; [Methodology](docs/methodology.md)

<a href="https://umitaltinozzz.github.io/docbenchtr/"><img src="docs/assets/search.gif" alt="3,866 pages line up into 20 documents, five are picked out and the evidence on one of them is highlighted" width="880"></a>

</div>

GraphRAG, RAPTOR, PageIndex, agents, visual retrieval, or plain hybrid search? Most RAG comparisons are in English and on short passages. DocBenchTR puts them side by side on laws, budgets, medical guidelines, academic texts and engineering specifications in Turkish, with the same questions and the same scoring for every method.

## What we found

- **Simple hybrid search came first.** BM25 plus dense vectors put the evidence in the top 5 pages for **90.1%** of questions, ahead of every tree, graph and agent method we ran.
- **A cross-encoder was the best upgrade.** Reranking hybrid results with a small dedicated model raised Recall@5 from **90.1 to 94.5**. Asking an LLM (Qwen3.5 9B) to do the same job lowered it to 77.2, mostly because it returned invalid page lists on some questions. That is a separate run from row 8 below (RRF constant 30 instead of 60), and the cross-encoder is a technique experiment, so it is not in the leaderboard.
- **More tokens did not buy more accuracy.** PageIndex tree search used about 25,800 input tokens per question and found 68.3%. Hybrid used about 5,000.
- **Tables and figures are different.** Gemini Embedding 2 ranks 10th overall but leads on table and figure questions with 83.8% (40 questions).

## Leaderboard

<a href="https://umitaltinozzz.github.io/docbenchtr/siralama.html"><img src="docs/assets/leaderboard.png" alt="Bar chart of Recall@5 for 21 methods, from Hybrid at 90.1 to the grep agent at 3.4"></a>

<details open>
<summary><b>All 21 methods</b></summary>

| # | Method | Family | Recall@5 % | Full-score answers % |
|--:|---|---|--:|--:|
| 1 | [**Hybrid (BM25 + E5, RRF)**](https://umitaltinozzz.github.io/docbenchtr/yontem/5.html) | Classic | **90.1** | 89.9 |
| 2 | [**Multi-hop**](https://umitaltinozzz.github.io/docbenchtr/yontem/9.html) | Hybrid + LLM | **89.1** | 88.3 |
| 3 | [**Multi-query**](https://umitaltinozzz.github.io/docbenchtr/yontem/8.html) | Hybrid + LLM | **88.7** | 88.2 |
| 4 | [Contextual Retrieval](https://umitaltinozzz.github.io/docbenchtr/yontem/7.html) | Hybrid + LLM | 87.2 | 88.0 |
| 5 | [BM25 + Turkish stemming](https://umitaltinozzz.github.io/docbenchtr/yontem/2.html) | Classic | 85.5 | 84.1 |
| 6 | [Dense (E5)](https://umitaltinozzz.github.io/docbenchtr/yontem/4.html) | Classic | 82.0 | 84.3 |
| 7 | [BM25](https://umitaltinozzz.github.io/docbenchtr/yontem/1.html) | Classic | 81.2 | 83.6 |
| 8 | [Hybrid + LLM rerank](https://umitaltinozzz.github.io/docbenchtr/yontem/6.html) | Hybrid + LLM | 74.8 | 76.3 |
| 9 | [RAPTOR †](https://umitaltinozzz.github.io/docbenchtr/yontem/10.html) | Tree | 74.2 | 75.7 |
| 10 | [Gemini Embedding 2](https://umitaltinozzz.github.io/docbenchtr/yontem/21.html) | Multimodal | 71.6 | 75.4 |
| 11 | [PageIndex tree search](https://umitaltinozzz.github.io/docbenchtr/yontem/p11.html) | Tree, vectorless | 68.3 | 68.8 |
| 12 | [Hybrid agent](https://umitaltinozzz.github.io/docbenchtr/yontem/17.html) | Agent | 67.0 | 75.1 |
| 13 | [Corrective RAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/16.html) | Self-checking | 67.0 | 69.3 |
| 14 | [ColQwen2](https://umitaltinozzz.github.io/docbenchtr/yontem/19.html) | Visual | 63.4 | 68.4 |
| 15 | [Self-reflective RAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/15.html) | Self-checking | 56.5 | 61.8 |
| 16 | [LightRAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/14.html) | Graph | 54.7 | 65.7 |
| 17 | [PageIndex agent](https://umitaltinozzz.github.io/docbenchtr/yontem/p12.html) | Tree, vectorless | 46.2 | 53.6 |
| 18 | [GraphRAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/13.html) | Graph | 29.3 | 41.6 |
| 19 | [Heading tree †](https://umitaltinozzz.github.io/docbenchtr/yontem/11.html) | Tree | 19.5 | 29.8 |
| 20 | [Heading agent †](https://umitaltinozzz.github.io/docbenchtr/yontem/12.html) | Agent | 15.4 | 23.4 |
| 21 | [Grep agent](https://umitaltinozzz.github.io/docbenchtr/yontem/3.html) | Agent | 3.4 | 6.7 |

</details>

642 answerable test questions. The difference between the three methods in bold is not statistically significant. † Our adaptation of the idea, not the authors' original software. Full-score answers come from an automatic judge that tends to be generous; use Recall@5 as the main metric. The grep and heading agents returned no pages for 524 and 366 of the 642 questions, mostly after hitting an eight-call limit they were not told about, so their scores also reflect our setup ([`donus.csv`](results/v1/tables/donus.csv)). Confidence intervals and Holm-corrected p values are in [`ana.csv`](results/v1/tables/ana.csv).

## See how each method works

Every method has its own page with an animated diagram, its score by question type and domain, and what we changed from the original.

<a href="https://umitaltinozzz.github.io/docbenchtr/yontemler.html"><img src="docs/assets/hybrid-flow.gif" alt="Animated hybrid search flow: pages are chunked, searched by BM25 and E5, merged with RRF, and the best pages go to the answer model" width="880"></a>

| | |
|---|---|
| [Leaderboard](https://umitaltinozzz.github.io/docbenchtr/siralama.html) | Filter by question type, domain and method family |
| [Compare](https://umitaltinozzz.github.io/docbenchtr/karsilastir.html) | Put any two methods next to each other |
| [Techniques](https://umitaltinozzz.github.io/docbenchtr/teknikler.html) | 23 single-change experiments: OCR, chunking, embeddings, vector stores, query rewriting, reranking |
| [Cost](https://umitaltinozzz.github.io/docbenchtr/maliyet.html) | Accuracy against input tokens per question |
| [RAG guide](https://umitaltinozzz.github.io/docbenchtr/rehber.html) | 28 short, illustrated topics in Turkish |

## The benchmark

| | |
|---|---|
| Documents | 20 Turkish PDFs, 3,866 pages, four each from law, finance, education, health and engineering |
| Questions | 750 in total: 75 for tuning, 675 for the final test (642 answerable, 33 unanswerable) |
| Question types | Direct fact, paraphrase, distractor, cross-section, table and figure, unanswerable |
| Main metric | Recall@5 over groups of evidence pages |
| Statistics | Document-level bootstrap intervals, exact paired tests, Holm correction |
| Answer model | Qwen3.5 9B for every method, judged by Granite 3.3 8B |
| Scale | 14,175 end-to-end tests, 229 million tokens, more than 46 hours on A100 GPUs |
| Labelling and judging | 1,500 independent annotations (two models, 750 questions each), 15,596 answers scored by the judge model |
| Human checks | 100 questions and 100 answers reviewed by a person |

Test questions and answer labels are not published, so the test set stays usable. Source documents are listed with links and SHA-256 hashes in [`sources.json`](data/v1/sources.json).

**Keep in mind:** 20 documents is a limited sample, the methods were told which document to search, and results hold for these models and settings. See [limitations](docs/methodology.md#limitations) and the [known problems and roadmap](ROADMAP.md).

## Quick start

```bash
git clone https://github.com/umitaltinozzz/docbenchtr.git
cd docbenchtr
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r tests/requirements-cpu.txt
python -m pytest          # runs on CPU, no model downloads
python site/yap.py        # builds the website into site/ (needs Node.js)
```

The full GPU run needs the private question package. The code for it is in [`scripts/v1/fullrun`](scripts/v1/fullrun).

## Repository layout

```text
docbenchtr/        Pilot pipeline
docbenchtr/v1/     Benchmark library: systems, chunking, embedding, evaluation, statistics
scripts/v1/        Corpus preparation, full experiment runner, GPU jobs, figures
results/v1/        Aggregate result tables (CSV, JSON) and figures (SVG, PNG)
docs/              Methodology, data schema, annotation guide, RAG guide
site/              Source of the interactive website
tests/             CPU test suite
```

The first 36-question pilot and its results are kept in [docs/pilot.md](docs/pilot.md).

## Contributing

Found a mistake, or want to suggest a method? [Open an issue](https://github.com/umitaltinozzz/docbenchtr/issues). If DocBenchTR is useful to you, a star helps other people find it.

## Citation

```bibtex
@software{altinoz2026docbenchtr,
  author = {Altınöz, Ümit},
  title  = {DocBenchTR: A RAG Benchmark for Long Turkish Documents},
  year   = {2026},
  url    = {https://github.com/umitaltinozzz/docbenchtr}
}
```

## License

Code is released under the [MIT License](LICENSE). The licence does not cover the source documents, which keep their own terms.
