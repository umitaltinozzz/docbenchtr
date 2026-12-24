# Roadmap

What comes after v1.0, in order of priority. There are no dates here. Published v1.0 results stay as they are; new runs get a new version number.

## Problems we know about

| Problem | What we know | Planned for |
|---|---|---|
| Agents often returned nothing | The grep agent gave no pages on 524 of 642 questions, the heading agent on 366. Most hit a call limit we had not told them about | v1.1 |
| Invalid page lists score zero | 83 questions for LLM reranking, 120 for Corrective, 135 for Self-reflective (including 3 empty lists) | v1.1 |
| Some methods are adaptations | RAPTOR, GraphRAG and LightRAG are our own versions, not the original software | v1.1 |
| The best parts were never combined | BGE-M3 and the cross-encoder were only tested separately | v1.1 |
| The judge is generous | 8 of 20 suspicious full-score answers were wrong when checked by hand | v2 |
| Few human checks | A person reviewed 100 of 750 questions and corrected 28 | v2 |
| Few documents | 20 documents, and tuning questions come from the same ones | v2 |
| The document is given | Methods were told which document to search | v2 |
| Test questions are private | This protects the test but prevents an exact outside rerun | Open tool |

## v1.0: published

- [x] 21 methods and 23 technique experiments on the same 675 test questions
- [x] Control runs: no document (2.3% full-score answers) and the correct evidence pages (93.5%)
- [x] Document-level confidence intervals with Holm correction
- [x] Empty and invalid page lists reported per method in [`donus.csv`](results/v1/tables/donus.csv)

## v1.1: a fairer comparison

Some v1.0 scores reflect our setup as much as the method. This version fixes that on the same documents. Every setting is chosen on the 75 tuning questions, then the test set is run once.

**Agents**
- [ ] Tell the agent its call limit and require a page list on the last call
- [ ] Make text search case-insensitive with Turkish letter rules (İ/i, I/ı)
- [ ] Save every tool call, so failures can be explained
- [ ] Run the same agents with at least one other controller model

**Invalid output**
- [ ] Restrict LLM reranking, Corrective and Self-reflective to the candidate pages
- [ ] Report recall on all questions and on questions with a valid page list side by side

**Original software in place of our adaptations**
- [ ] RAPTOR with the authors' code and clustering
- [ ] LightRAG, after a two-document trial
- [ ] Microsoft GraphRAG, only if the trial shows that a small local model can build a usable graph

**Best parts together**
- [ ] BGE-M3 with the cross-encoder
- [ ] Turkish stemming with the cross-encoder
- [ ] BGE-M3, stemming and the cross-encoder

BGE-M3 (92.5) and the cross-encoder (94.5) each beat plain Hybrid (90.1) on Recall@5 when tested alone; only the cross-encoder's gain holds after Holm correction. Whether the gains add up is unknown.

## v2: new data

- [ ] New documents that played no part in tuning, with the split made by document
- [ ] More questions checked by people, and more unanswerable questions
- [ ] A second judge model, compared against human scores
- [ ] Search across the whole collection, without being told which document to use
- [ ] Turkish test sets: suffixes, negation, OCR errors, abbreviations, old legal terms
- [ ] Choosing text or visual search per question, without giving the system the question type

## Open tool

- [ ] One command to score your own RAG system
- [ ] A small public question set that is separate from the hidden test set
- [ ] Exact commands and model revisions for every experiment
- [ ] A way to submit results to the leaderboard

## Not planned for now

More methods, a REST API and framework plugins. Making the current comparison more reliable comes first.

Want to help or disagree with the order? [Open an issue](https://github.com/umitaltinozzz/docbenchtr/issues).
