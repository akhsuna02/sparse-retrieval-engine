# Sparse Retrieval Engine

**BM25 · RM3 pseudo-relevance feedback · compressed indexing**

A Python search engine implementing lexical retrieval from scratch, developed for COL7364/764 (Information Retrieval), IIT Delhi. The engine builds a compact persistent index, reconstructs inverted postings in a separate process, and ranks documents using configurable BM25 and query expansion. No existing search/indexing library or pretrained model is used in the retrieval path.

## Highlights

| Metric | Reported TREC-COVID development benchmark |
|---|---:|
| Documents | 171,332 |
| Vocabulary | 145,448 terms |
| Index construction | 14.48 s |
| Index loading | 11.24 s |
| On-disk index | 19,146,541 bytes (19.15 MB) |
| Mean / maximum query latency | 8.27 / 10.89 ms |

These are historical measurements from the project report, not a new benchmark. Loading is measured separately from query latency; timings depend on hardware and corpus. The report's local rank_bm25 comparison took 884 ms/query (approximately 107× the reported engine latency).

## Architecture

~~~mermaid
flowchart TD
    A[JSONL corpus] --> B[Shared text analyzer]
    B --> C[Per-document term frequencies]
    C --> D[Sorted term IDs and delta gaps]
    D --> E[VByte encoding and zlib compression]
    E --> F[Persistent forward index and metadata]
    F --> G[Load and reconstruct inverted postings]
    G --> H[Precomputed BM25 statistics]
    Q[User query] --> I[Same analyzer and OOV fallback]
    I --> J[First-pass BM25]
    H --> J
    J --> K[Top feedback documents]
    K --> L[RM3 term distribution and interpolation]
    L --> M[Weighted BM25 scoring]
    H --> M
    M --> N[Top-k document IDs and scores]
~~~

## Core concepts and design decisions

### Text analysis

Documents and queries use the same configurable analyzer. Lowercasing, letter/digit splitting, a minimal 49-word stoplist, Porter stemming and a minimum token length of two reduce vocabulary fragmentation. For example, covid-19, covid19 and covid 19 produce the same tokens. Analyzer settings are saved with the index to prevent indexing/query mismatch.

### Forward and inverted indexes

An inverted index maps each term to documents and term frequencies, while a forward index maps each document to its terms and frequencies. Only the forward representation, vocabulary, document IDs and metadata are persisted. At load time, document lengths, document frequencies and inverted postings are reconstructed. Positions are optional and disabled in the final configuration.

Sorted term IDs are delta-encoded so small gaps can be represented compactly. Variable-byte encoding stores integers in groups of seven payload bits; zlib then compresses the resulting streams. This avoids persisting redundant index structures. The report measured a reduction from 29.6 MB to 18.3 MB in an intermediate compression experiment.

### Ranking models

- **Boolean AND/OR:** intersection or union of postings; OR can rank by query-term matches.
- **Vector-space model:** ltc.lnc TF-IDF weighting with cosine normalization (IDF on query terms, logarithmic TF weights).
- **BM25:** term-frequency saturation and document-length normalization, using non-negative IDF. For query term weights $w_t$, the score is:

$$
S(d,q)=\sum_{t\in q} w_t\log\left(1+\frac{N-df_t+0.5}{df_t+0.5}\right)\frac{tf_{t,d}(k_1+1)}{tf_{t,d}+k_1(1-b+b|d|/\overline{|d|})}.
$$

Here $k_1$ controls TF saturation and $b$ controls length normalization. Posting-wise NumPy accumulation and precomputed saturation factors reduce query overhead.

### RM3 pseudo-relevance feedback

The first BM25 pass selects the top feedback documents. Their normalized BM25 scores weight per-document maximum-likelihood term distributions, producing an approximate relevance model:

$$P(t\mid R)=\sum_{d\in D_f} \widetilde{s}(d,q)\frac{tf_{t,d}}{|d|}.$$

The top expansion terms are retained and normalized, then interpolated with the original query distribution:

$$P_{RM3}(t)=\alpha P(t\mid q)+(1-\alpha)P(t\mid R).$$

A second weighted BM25 pass returns the final ranking. The implementation uses normalized BM25 scores as feedback weights, rather than a separate query-likelihood estimator. An all-OOV query can fall back to neighboring vocabulary terms with a sufficiently long shared prefix. Optional sequential dependence (SDM) proximity scoring remains implemented but disabled because experiments did not justify its cost.

## Experimental results

Historical comparison on 50 TREC-COVID development topics, from the project report (Section 3):

| Model | nDCG@10 | MAP@10 | MRR | P@10 |
|---|---:|---:|---:|---:|
| Boolean OR | 0.2377 | 0.0038 | 0.4063 | 0.3160 |
| VSM cosine | 0.2487 | 0.0050 | 0.4252 | 0.2800 |
| BM25 (0.9, 0.4) | 0.5701 | 0.0129 | 0.8450 | 0.6480 |
| Tuned BM25 (1.5, 0.6) | 0.6173 | 0.0147 | 0.8880 | 0.6780 |
| BM25 + RM3 (submitted alpha = 0.8) | 0.6520 | 0.0163 | 0.8873 | 0.7260 |
| BM25 + RM3 (dev-optimal alpha = 0.2) | 0.7004 | 0.0176 | — | — |

The dev-optimal RM3 experiment improves nDCG@10 by approximately 22.9% relative to the textbook BM25 baseline; the submitted configuration improves it by 14.4%. Other report experiments used different analyzer/configuration generations, so their metrics should not be combined as a single controlled comparison.

### Generalization and error analysis

- Parameter sweeps used five folds of development topics to assess score stability; a fine-grid winner was rejected after paired per-query comparisons suggested its improvement was driven by a few topics.
- Aggressive expansion helped on development data, but lighter feedback worked better on the held-out collection. Held-out nDCG@10 moved from 0.1785 to 0.1859 to 0.1988 across submissions; the last change also added OOV fallback, so it cannot be attributed solely to alpha.
- A diagnostic oracle reranking of the retrieved top 100 achieved 0.9837 nDCG@10 on the development set, versus 0.6529 for the measured ranking. This is an upper-bound diagnostic using relevance labels, not a deployable scorer.
- Lexical overlap can miss semantic intent, geographic constraints and fine-grained relevance. Proximity scoring, stronger stoplists, alternative feedback weighting and duplicate suppression did not provide reliable gains in the reported experiments.

### Final configuration

| Parameter | Value |
|---|---|
| BM25 k1 / b | 1.5 / 0.6 |
| RM3 feedback documents / terms | 20 / 15 |
| Original-query weight alpha | 0.8 |
| Tokenizer | Letter and digit runs |
| Stemmer | Porter |
| Position storage / SDM | Off / off |

Edit submission/config.py to experiment. Rebuild the index after changing analyzer or position settings.

## Getting started

Python 3.12 is the original course target; Linux is recommended. The core retrieval dependencies are NumPy and NLTK; the full requirements include evaluation and dataset utilities.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
bash scripts/smoke_test.sh
~~~

The bundled toy corpus provides a small offline demonstration. The smoke test runs the evaluator in separate build and query processes and writes TREC results and JSON metrics to runs/.

### Use the retrieval API

From the repository root:

~~~python
from submission.retrieve import build_index, load_index, retrieve

build_index('data/toy/corpus.jsonl', 'index')
load_index('index')
print(retrieve('coffee', k=5))
~~~

Corpus format: one JSON object per line with doc_id and text fields. Queries use tab-separated query ID and text; relevance labels use TREC qrels format. The API returns (doc_id, score) pairs in ranked order.

### Full benchmark

~~~bash
python scripts/download_full_corpus.py --dataset beir/trec-covid
python -m harness.run_harness \
  --corpus data/full/corpus.jsonl \
  --queries data/full/queries_dev.tsv \
  --qrels data/full/qrels_dev.txt \
  --run-out runs/full_run.trec \
  --report-out runs/full_report.json
~~~

The full dataset is downloaded separately; private course evaluation data are not included. The downloader uses the dataset's default query text; exact historical reproduction requires the same question-only topic representation and configurations used in the report. The included sweep and report scripts cover some, not all, reported experiments.

### Docker

~~~bash
docker build -t sparse-retrieval-engine .
docker run --rm sparse-retrieval-engine
~~~

## Repository structure

~~~text
.
├── submission/                  # Retrieval implementation
│   ├── preprocessing.py         # Shared analyzer
│   ├── indexer.py               # Build, persist, reconstruct index
│   ├── vbyte.py                 # Integer compression
│   ├── bm25.py                  # Vectorized probabilistic ranking
│   ├── boolean_vsm.py           # Boolean and TF-IDF cosine retrieval
│   ├── rm3.py                   # Feedback and expansion
│   ├── sdm.py                   # Optional proximity features
│   ├── custom_scorer.py         # Ranking pipeline and OOV handling
│   ├── corpus_utils.py          # Corpus loading
│   └── retrieve.py / config.py  # Public API and parameters
├── harness/                     # Course evaluation and TREC I/O
├── tests/                       # Retriever, compression, metric and API tests
├── scripts/                     # Download, sweeps, report data, smoke test
├── data/toy/                    # Small demonstration corpus
├── docs/                        # Original starter documentation
├── runs/                        # Generated outputs (ignored by Git)
├── Dockerfile
└── requirements.txt
~~~

## References and provenance

- Course scaffold: [COL7364 IIT Delhi starter repository](https://github.com/col7364iitd/2026-a1-student/). The evaluation harness, TREC I/O, toy data and Docker scaffold originate from the course; the retrieval implementation and experiment scripts were developed for the project.
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval*, chapters 5–6 (compression and vector-space retrieval).
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009).
- Lavrenko and Croft, *Relevance-Based Language Models* (2001); Abdul-Jaleel et al., UMass TREC 2004 work (RM3).
- Metzler and Croft, *A Markov Random Field Model for Term Dependencies* (2005).

**AI disclosure:** The original report declares use of Claude Code for implementation, experiment scripts and report preparation. ChatGPT assisted with repository packaging and this README.

**Publication:** This project originated as an individual course assignment. Keep it private unless the instructor permits public sharing of the implementation and tuned parameters. No new license is asserted for the course scaffold.

**Upload status:** Source files are pending import from the prepared project archive. The setup instructions above apply after that import.
