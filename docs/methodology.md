# Methodology

## Task

Each method receives a question and the document it belongs to, and returns a ranked list of physical PDF pages. The answer model then reads the first five pages.

## Data

20 Turkish PDFs with 3,866 pages: four documents each from law, finance, education, health and engineering. Links, page counts and SHA-256 hashes are in [`data/v1/sources.json`](../data/v1/sources.json).

There are 750 questions. 75 were used to choose settings and 675 were held out for the final test. 642 test questions are answerable and 33 are not. Language models drafted the questions and evidence pages, and two models labelled them independently. A person reviewed 100 records: 62 accepted, 28 corrected, 10 rejected. All 10 rejected records were unanswerable questions; they were checked and kept as unanswerable.

## Retrieval score

Evidence is stored as groups of pages. A question may need several groups, and a group may have interchangeable alternatives. Recall@5 is the share of required groups fully covered by the first five pages. A method that fails to return a valid page list scores zero for that question.

## Answer score

Qwen3.5 9B writes the answer for every method. Granite 3.3 8B judges it. A person also scored 100 answers to 50 questions and agreed with the judge on 85.

## Statistics

Questions from the same document are not independent, so confidence intervals resample whole documents (10,000 draws). Paired differences use an exact two-sided test at document level. Holm correction covers the comparisons against Hybrid, and separately the 23 technique experiments.

## Technique experiments

Hybrid stays fixed and one part changes at a time: text extraction, chunking, embedding model, vector store, query transformation, postprocessing or metadata filter. Results are in [`teknik.csv`](../results/v1/tables/teknik.csv).

## Limitations

- **The judge is generous.** We checked 20 suspicious full-score Hybrid answers by hand and 8 were clearly wrong. Recall@5 is not affected.
- **Some methods are adaptations.** RAPTOR, GraphRAG, LightRAG, Self-reflective, Corrective and the heading methods are not the authors' original software. Their scores should not be read as scores of those projects.
- **Agent scores also reflect our setup.** The grep agent returned no pages for 524 of 642 questions and the heading agent for 366, mostly after reaching an eight-call limit that the prompt did not mention. Grep was case-sensitive by default. Counts are in [`donus.csv`](../results/v1/tables/donus.csv).
- **Invalid page lists score zero.** There is no fallback. This cost LLM reranking 10.7 of the 15.3 points it lost against Hybrid, and also affected Corrective and Self-reflective.
- **PageIndex could not index two documents.** Those questions count as zero. The tables also report the 18-document subset.
- **20 documents is a limited sample.** Tuning questions came from the same documents.
- **The document is known in advance.** Finding the right document in a large collection was not measured.
- **ColiVara was not measured** because the service returned a storage error.
- **Time and price are not compared.** Methods ran on different GPUs with different parallelism.
