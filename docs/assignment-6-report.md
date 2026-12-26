# Assignment 6 — Retrieval Evaluation Report

**Project:** TechMart RAG from Scratch  
**Track:** Agentic AI  
**Evaluation date:** 26 December 2026  
**Python:** 3.13.17  
**Embedding model:** `intfloat/multilingual-e5-small`  
**Corpus:** 102 chunks  
**Golden dataset:** 20 questions

---

## 1. Executive Summary

The objective of Assignment 6 was to evaluate and compare different retrieval strategies using a fixed corpus and a golden evaluation dataset.

Three retrieval versions were evaluated:

- **V0:** Vector-only retrieval.
- **V1:** BM25 + Vector retrieval with Reciprocal Rank Fusion (RRF).
- **V2:** Full retrieval pipeline combining query rewriting, BM25, vector retrieval, RRF, neighbor-context expansion, and CrossEncoder reranking.

The final results show that V2 achieved **100% Micro Recall@5 and 100% Macro Recall@5**, retrieving all 24 expected relevant chunks across 17 answerable questions.

V1 performed below the V0 baseline, demonstrating that hybrid retrieval does not automatically improve retrieval quality.

## 2. Evaluation Objectives

The experiment aimed to:

1. Establish a vector-only retrieval baseline.
2. Evaluate the effect of combining keyword and semantic retrieval.
3. Evaluate the full retrieval pipeline.
4. Compare retrieval performance using the same golden dataset.
5. Record reproducible evaluation evidence.
6. Identify strengths, weaknesses, and limitations of each approach.

## 3. Dataset and Experimental Setup

### 3.1 Corpus

| Property | Value |
|---|---:|
| Corpus documents/chunks | 102 |
| Golden questions | 20 |
| Answerable questions | 17 |
| Refusal questions | 3 |
| Expected relevant chunks | 24 |

The three refusal questions were excluded from Recall@5 because they do not have expected relevant chunk IDs. Refusal behavior requires separate answer-generation evaluation.

### 3.2 Embedding configuration

| Setting | Value |
|---|---|
| Model | `intfloat/multilingual-e5-small` |
| Dimensions | 384 |
| Device | CPU |
| Document prefix | `passage:` |
| Query prefix | `query:` |
| Normalized embeddings | True |

The same embedding model and corpus were used across the three versions.

### 3.3 Evaluation metrics

**Recall@5**

Recall@5 measures how many expected relevant chunks are present in the top five retrieved results.

\[
Recall@5 = \frac{\text{Relevant chunks retrieved in top 5}}{\text{Total expected relevant chunks}}
\]

**Micro Recall@5**

Micro Recall aggregates relevant chunk hits across all evaluated questions.

\[
Micro\ Recall@5 =
\frac{\text{Total relevant chunks retrieved}}
{\text{Total expected relevant chunks}}
\]

**Macro Recall@5**

Macro Recall calculates Recall@5 independently for each question and averages the results.

\[
Macro\ Recall@5 =
\frac{\sum_{i=1}^{N} Recall_i@5}{N}
\]

Both metrics were used to understand overall retrieval performance and per-question performance.

---

## 4. V0 — Vector-Only Baseline

### Configuration

| Setting | Value |
|---|---|
| Retrieval method | Vector-only |
| Embedding model | `intfloat/multilingual-e5-small` |
| Embedding dimensions | 384 |
| Top K | 5 |
| BM25 | Disabled |
| Hybrid search | Disabled |
| Query rewriting | Disabled |
| Reranker | None |

### Results

| Metric | Result |
|---|---:|
| Evaluated questions | 17 |
| Expected relevant chunks | 24 |
| Retrieved relevant chunks | 22 |
| Micro Recall@5 | 91.67% |
| Macro Recall@5 | 94.12% |

### Analysis

The vector-only baseline performed strongly, retrieving 22 out of 24 expected relevant chunks.

Two expected chunks were missed:

- Question 3: `shipping_policy_chunk_001`
- Question 10: `warranty_policy_chunk_001`

This established a strong baseline for subsequent experiments.

**Evidence:** `reports/assignment-6/v0-baseline.json`

---

## 5. V1 — Hybrid Retrieval with RRF

### Configuration

V1 combined BM25 keyword retrieval and vector semantic retrieval using Reciprocal Rank Fusion.

| Setting | Value |
|---|---|
| BM25 candidate K | 5 |
| Vector candidate K | 5 |
| Final Top K | 5 |
| RRF constant (k) | 60 |
| Zero-score BM25 results | Filtered |
| Query rewriting | Disabled |
| Neighbor expansion | Disabled |
| Reranker | None |

### Results

| Metric | Result |
|---|---:|
| Evaluated questions | 17 |
| Expected relevant chunks | 24 |
| Retrieved relevant chunks | 19 |
| Micro Recall@5 | 79.17% |
| Macro Recall@5 | 82.35% |

### Analysis

V1 retrieved 19 out of 24 expected relevant chunks.

Its Micro Recall@5 decreased by 12.50 percentage points compared with V0.

Candidate inspection revealed two important patterns:

1. For some questions, the relevant chunk appeared in the vector candidate list but was pushed outside the final top five after rank fusion.
2. For other questions, the relevant chunk was missing from both candidate lists, indicating a candidate-generation problem rather than only a fusion-ranking problem.

This experiment demonstrates that combining keyword and semantic retrieval does not guarantee better results. Candidate selection, ranking, and fusion configuration all influence retrieval quality.

**Evidence:** `reports/assignment-6/v1-hybrid.json`

---

## 6. V2 — Full Retrieval Pipeline with Reranking

### Configuration

V2 evaluated the complete retrieval pipeline.

| Component | Configuration |
|---|---|
| BM25 retrieval | Enabled |
| Vector retrieval | Enabled |
| Embedding model | `intfloat/multilingual-e5-small` |
| Embedding dimensions | 384 |
| BM25 candidate K | 10 |
| Vector candidate K | 10 |
| RRF constant | 60 |
| Hybrid candidates | 10 |
| Query rewriting | Enabled |
| Neighbor expansion | Previous, current, next |
| CrossEncoder | `Horizon-Labs/multilingual-reranker-small` |
| Reranker device | CPU |
| Final Top K | 5 |
| Retrieval query | Rewritten query |
| Reranking query | Original query |
| Restrictive metadata filters | None |

### Pipeline flow

1. Receive the original user query.
2. Rewrite the query using configured expansion terms.
3. Apply the available document-filtering stage with no restrictive filters.
4. Retrieve candidates using BM25 and vector search.
5. Combine rankings using Reciprocal Rank Fusion.
6. Select the hybrid candidate set.
7. Expand candidates with previous/current/next neighboring chunks.
8. Apply CrossEncoder reranking using the original query.
9. Return the final top-five reranked documents.

### Results

| Metric | Result |
|---|---:|
| Evaluated questions | 17 |
| Expected relevant chunks | 24 |
| Retrieved relevant chunks | 24 |
| Micro Recall@5 | **100%** |
| Macro Recall@5 | **100%** |
| Questions with missed chunks | 0 |

Every expected relevant chunk was retrieved within the top five results.

**Evidence:** `reports/assignment-6/v2-reranking.json`

---

## 7. Comparative Results

### 7.1 Overall comparison

| Metric | V0 | V1 | V2 |
|---|---:|---:|---:|
| Method | Vector-only | BM25 + Vector + RRF | Full pipeline |
| Questions | 17 | 17 | 17 |
| Expected chunks | 24 | 24 | 24 |
| Retrieved chunks | 22 | 19 | 24 |
| Micro Recall@5 | 91.67% | 79.17% | **100%** |
| Macro Recall@5 | 94.12% | 82.35% | **100%** |

### 7.2 Performance changes

| Comparison | Micro Recall change |
|---|---:|
| V1 vs V0 | -12.50 percentage points |
| V2 vs V0 | +8.33 percentage points |
| V2 vs V1 | +20.83 percentage points |

### 7.3 Findings

**Finding 1 — Strong vector baseline**

Vector-only retrieval already achieved 91.67% Micro Recall@5.

**Finding 2 — Hybrid retrieval requires careful tuning**

BM25 + Vector + RRF achieved lower recall than the vector-only baseline in this experiment.

**Finding 3 — Full pipeline achieved the best result**

V2 achieved 100% Micro and Macro Recall@5.

**Finding 4 — Retrieval components work as a pipeline**

Query expansion, candidate retrieval, rank fusion, neighboring context, and reranking were evaluated together in V2.

---

## 8. Limitations and Experimental Validity

The following limitations should be considered when interpreting the results.

### 8.1 V2 is not an isolated reranker experiment

V2 introduced multiple capabilities together:

- Query rewriting
- Hybrid retrieval
- Neighbor-context expansion
- CrossEncoder reranking

Therefore, the improvement cannot be attributed exclusively to the CrossEncoder.

A controlled experiment changing only the reranker would be needed to measure its independent contribution.

### 8.2 Dataset size

The evaluation used 17 answerable questions and 24 expected relevant chunks.

The 100% result is valid for this golden dataset, but it does not guarantee 100% recall on unseen production queries.

### 8.3 Recall does not measure answer quality

Recall@5 evaluates whether expected relevant chunks are retrieved.

It does not independently establish:

- Generated answer correctness
- Citation correctness
- Faithfulness to source documents
- Refusal accuracy
- User satisfaction

These require separate evaluation metrics and test cases.

### 8.4 Refusal evaluation

Three refusal questions were excluded from retrieval Recall@5.

Their refusal behavior must be evaluated separately at the generation layer.

### 8.5 Hardware and reproducibility

Both embedding and reranking models were evaluated on CPU.

Model versions, dataset contents, and evaluation configurations should remain fixed when reproducing these experiments.

---

## 9. Conclusion

Assignment 6 successfully evaluated three retrieval configurations for the TechMart RAG system.

The vector-only baseline achieved 91.67% Micro Recall@5. The initial hybrid configuration achieved 79.17%, showing that combining BM25 and vector retrieval does not automatically improve performance.

The full V2 pipeline achieved 100% Micro Recall@5 and 100% Macro Recall@5 on the 17 answerable golden questions, retrieving all 24 expected relevant chunks.

The key technical lesson is that retrieval quality depends not only on selecting retrieval algorithms, but also on candidate generation, query formulation, ranking, context construction, and evaluation methodology.

**Final result:** V2 was the strongest-performing configuration among the three evaluated versions on the current TechMart golden dataset.

---

## 10. Evidence Files

The following JSON reports contain the detailed experimental evidence.

| File | Description |
|---|---|
| `reports/assignment-6/v0-baseline.json` | Vector-only baseline results |
| `reports/assignment-6/v1-hybrid.json` | BM25 + Vector + RRF results |
| `reports/assignment-6/v2-reranking.json` | Full pipeline results |

Each report preserves per-question retrieval results and evaluation metrics.

## 11. Final Assignment Checklist

- [x] Establish V0 vector-only baseline.
- [x] Evaluate V0 using the golden dataset.
- [x] Save V0 evidence.
- [x] Evaluate V1 hybrid retrieval.
- [x] Save V1 evidence.
- [x] Evaluate V2 full retrieval pipeline.
- [x] Save V2 evidence.
- [x] Verify V2 metrics independently.
- [x] Compare V0, V1, and V2.
- [x] Document experimental findings and limitations.
- [ ] Add this report to the repository.
- [ ] Verify Git status and commit documentation.
- [ ] Verify GitHub evidence and final submission requirements.

---

**Report status:** Prepared from the recorded evaluation outputs. Repository commit and submission verification are pending.