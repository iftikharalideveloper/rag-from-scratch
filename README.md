# TechMart RAG — From Scratch

A document-grounded Retrieval-Augmented Generation (RAG) system for **TechMart**, a fictional Pakistani electronics e-commerce store.

TechMart RAG answers questions about products, policies, buying guides, troubleshooting, and customer documentation using a custom retrieval pipeline. It combines keyword and semantic retrieval, Reciprocal Rank Fusion (RRF), neighbor-context expansion, CrossEncoder reranking, and structured Gemini responses with citation validation.

**Demo:** [https://drive.google.com/file/d/1j-S_LdL97ryM28tYtEV3F1rVsPNGnOBA/view?usp=drive_link]

---

## Evaluation Results

### Final System Retrieval Evaluation

The final retrieval pipeline (V2) was evaluated against a frozen, human-written dataset of 20 questions.

| Metric | Result |
|---|---:|
| Golden questions | 20 |
| Answerable questions | 17 |
| Must-refuse questions | 3 |
| Corpus chunks | 102 |
| Recall@5 — Micro | 100% |
| Recall@5 — Macro | 100% |

Recall@5 was calculated over the 17 answerable questions. All 24 expected relevant chunk instances were retrieved within the top five results.

### Generation Evaluation

| Metric | Result |
|---|---:|
| Successful generation records | 20/20 |
| Correct refusal classifications | 20/20 |
| Must-refuse accuracy | 3/3 |
| Answerable responses with citations | 17/17 |
| Valid citation IDs | 17/17 |

These results measure the current frozen evaluation set. They should not be interpreted as a guarantee of performance on unseen queries.

### Token Usage and Estimated API Cost

Model: `gemini-3.5-flash-lite`

| Metric | Total | Average per question |
|---|---:|---:|
| Input tokens | 35,132 | 1,756.60 |
| Output tokens | 3,331 | 166.55 |
| Total tokens | 38,463 | 1,923.15 |

Estimated cost using published Global standard rates:

| Token type | Rate per 1M tokens | Estimated cost |
|---|---:|---:|
| Input | $0.30 | $0.010540 |
| Output | $2.50 | $0.008328 |
| **Total** | | **$0.018867** |

This estimate assumes all input tokens are billed at the standard uncached input rate. Actual charges may vary depending on cached tokens, API billing configuration, applicable pricing tier, and other usage-related charges.

**Estimated average cost per question:** approximately $0.000943 USD.

Pricing reference: https://cloud.google.com/model-garden/pricing

---

## Assignment 6 — Retrieval Evaluation

Assignment 6 evaluated retrieval performance by comparing three retrieval configurations against the same frozen golden dataset.

The evaluation was conducted on the TechMart corpus using 20 human-written questions, including answerable questions and must-refuse questions.

### Evaluation Dataset

| Metric | Result |
|---|---:|
| Golden questions | 20 |
| Direct questions | 6 |
| Paraphrase questions | 5 |
| Exact-term questions | 3 |
| Multi-part questions | 3 |
| Must-refuse questions | 3 |
| Answerable questions included in Recall@5 | 17 |
| Expected relevant chunk instances | 24 |
| Corpus chunks | 102 |
| Retrieval cutoff (k) | 5 |

Must-refuse questions have no expected relevant chunks and are excluded from Recall@5.

### V0 vs V1 vs V2 Results

| Run | Retrieval configuration | Micro Recall@5 | Macro Recall@5 |
|---|---|---:|---:|
| V0 | Vector-only baseline | 91.67% (22/24) | 94.12% |
| V1 | BM25 + Vector + RRF | 79.17% (19/24) | 82.35% |
| V2 | Full retrieval pipeline | 100% (24/24) | 100% |

### Retrieval Score Comparison

```mermaid
xychart-beta
    title "Recall@5 — Micro Comparison"
    x-axis ["V0 Vector", "V1 Hybrid", "V2 Full"]
    y-axis "Recall (%)" 0 --> 100
    bar [91.67, 79.17, 100]
```

### What Changed Between Runs?

**V0 — Baseline**

The original Assignment 5 vector-only retriever was used as the baseline without changing its retrieval configuration.

- Vector-only retrieval.
- 22 of 24 expected relevant chunks retrieved.
- Micro Recall@5: 91.67%.
- Macro Recall@5: 94.12%.

**V1 — Hybrid Retrieval**

BM25 keyword retrieval was added alongside vector retrieval. Reciprocal Rank Fusion (RRF) combined the two ranked result lists.

- BM25 keyword retrieval.
- Vector semantic retrieval.
- Reciprocal Rank Fusion (RRF).
- 19 of 24 expected relevant chunks retrieved.
- Micro Recall@5: 79.17%.
- Macro Recall@5: 82.35%.

V1 achieved lower Recall@5 than V0 on this particular evaluation dataset.

This demonstrates that adding hybrid retrieval does not automatically improve retrieval performance. The result depends on the dataset, ranking behavior, and retrieval configuration.

**V2 — Full Retrieval Pipeline**

V2 included the complete retrieval pipeline with additional retrieval improvements:

- Query rewriting.
- BM25 and vector retrieval.
- Reciprocal Rank Fusion.
- Neighbor-context expansion.
- CrossEncoder reranking.

V2 retrieved all 24 expected relevant chunk instances within the top five results.

- Micro Recall@5: 100%.
- Macro Recall@5: 100%.

Its 100% Recall@5 is an observed result on this frozen evaluation dataset, not a guarantee of general retrieval performance.

**Evaluation limitation:** V2 introduced multiple improvements together. Therefore, this comparison does not isolate the individual contribution of query rewriting, neighbor expansion, or CrossEncoder reranking.

### Evaluation Method

Recall@5 measures the proportion of expected relevant chunks retrieved within the top five results.

\[
Recall@5 =
\frac{\text{Relevant chunks retrieved in top 5}}
{\text{Total expected relevant chunks}}
\]

The same golden dataset and retrieval cutoff were used for all runs.

The V0 and V1 comparison provides the baseline-versus-change evaluation. V2 is an additional experiment evaluating the final retrieval pipeline.

### Assignment 6 Deliverables

The evaluation work is maintained in the same GitHub repository.

| Deliverable | File |
|---|---|
| Golden evaluation dataset | `golden.json` |
| V0 evaluation | `scripts/evaluate_v0.py` |
| V1 evaluation | `scripts/evaluate_v1.py` |
| V2 evaluation | `scripts/evaluate_v2.py` |
| V0 results | `reports/assignment-6/v0-baseline.json` |
| V1 results | `reports/assignment-6/v1-hybrid.json` |
| V2 results | `reports/assignment-6/v2-reranking.json` |
| Assignment 6 report | `docs/assignment-6-report.md` |

The evaluation deliverables were committed and pushed to GitHub.

**Commit:** `be9c615` — `Complete Assignment 6 retrieval evaluation`

### Evaluation Scope and Limitations

- Recall@5 measures retrieval coverage, not answer correctness or faithfulness.
- Must-refuse questions are evaluated separately rather than included in retrieval recall.
- The 100% V2 result applies to the 17 answerable questions in this frozen dataset.
- A larger and more diverse dataset would be needed to assess generalization.
- The V2 comparison does not establish the causal contribution of any single added component.

---

## Architecture

### Retrieval and Generation Pipeline

The online query pipeline rewrites the user's query, retrieves candidate chunks through keyword and semantic search, combines their rankings, expands neighboring context, and reranks candidates before generation.

```mermaid
flowchart TD
    A[User Query] --> B[Query Rewriting]

    B --> C[BM25 Keyword Retrieval]
    B --> D[Vector Semantic Retrieval]

    C --> E[Reciprocal Rank Fusion]
    D --> E

    E --> F[Optional Metadata Filtering]
    F --> G[Neighbor Context Expansion]
    G --> H[CrossEncoder Reranking]
    H --> I[Top-K Context Chunks]

    I --> J[Gemini Structured Generation]
    J --> K[Pydantic Response Validation]
    K --> L[Citation Validation]
    L --> M[CLI Answer or Refusal]
```

### Ingestion Pipeline

The ingestion pipeline processes different source formats, extracts their content, creates metadata-aware chunks, and prepares the keyword and vector indexes.

```mermaid
flowchart TD
    A[Source Files] --> B[Source Type Detection]

    B --> C[Markdown and Text]
    B --> D[Digital PDF]
    B --> E[Scanned PDF]
    B --> F[Product JSON]

    C --> G[Load and Extract]
    D --> G

    E --> H[OCR Fallback]
    H --> G

    F --> I[Product Validation and Transformation]

    G --> J[Metadata-Aware Chunking]
    I --> J

    J --> K[102 Corpus Chunks]

    K --> L[BM25 Keyword Index]
    K --> M[Local Embedding Model]

    M --> N[Vector Search Index]
```

### Architecture Overview

The project has two main stages:

- **Ingestion stage:** Source documents and product data are processed into metadata-aware chunks. These chunks are used to build the BM25 keyword index and vector search index.
- **Query stage:** User queries pass through rewriting, hybrid retrieval, ranking, neighbor-context expansion, and reranking. The selected context is passed to Gemini for structured, citation-validated generation.

---

## Project Features

- Custom character-based chunker with configurable chunk size and overlap.
- Markdown, text, digital PDF, scanned PDF, and structured product JSON ingestion.
- OCR fallback for scanned documents.
- Metadata-aware chunks with document IDs, chunk IDs, source, type, page, and product metadata where applicable.
- Local semantic embeddings using Sentence Transformers.
- BM25 keyword retrieval.
- Vector similarity search using NumPy.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Optional metadata filtering.
- Neighbor-context expansion.
- CrossEncoder reranking.
- Deterministic query rewriting for selected terminology.
- Structured Gemini responses validated with Pydantic.
- Citation validation against retrieved context.
- Explicit refusal when the available context does not support an answer.
- Interactive command-line interface.
- Frozen golden evaluation dataset and Recall@5 evaluation scripts.
- Retrieval and generation evaluation reports.

## Corpus

The TechMart knowledge base contains:

- Customer documentation and product information.
- Return, refund, shipping, payment, warranty, and cancellation policies.
- Laptop and smartphone buying guides.
- Laptop and smartphone troubleshooting guides.
- A scanned device-care manual.

The loaded corpus currently contains **102 chunks** with unique chunk IDs.

## Design Decisions

### Custom Chunking

The project uses a 700-character chunk size and 100-character overlap. These settings were retained to preserve the existing chunk identifiers and validated evaluation results. They are practical project settings, not a claim of benchmark-optimal chunking.

### Hybrid Retrieval

BM25 helps retrieve exact terms, identifiers, and product-related keywords. Vector retrieval helps find semantically related content even when the query uses different wording.

Reciprocal Rank Fusion combines both ranked result lists before further retrieval processing and reranking.

### Neighbor-Context Expansion

Neighbor-context expansion adds relevant surrounding chunks to improve the availability of context when information spans multiple adjacent chunks.

### Local Embeddings and Reranking

Embedding and reranking models run locally on CPU. This avoids a separate paid embedding API dependency, at the cost of local memory and processing requirements.

### Grounded Generation

Gemini receives retrieved context and is instructed to answer using that context. The response follows a structured Pydantic schema.

Citation validation ensures returned citation IDs belong to the retrieved context. It does not independently prove that every factual claim is semantically supported; that remains an important evaluation consideration.

### Refusal Behavior

When the context does not contain the requested information, the system should refuse rather than invent an answer. Refusal responses contain no citations.

### Evaluation Discipline

The golden dataset is frozen and committed as `golden.json`. Retrieval evaluation excludes must-refuse questions from Recall@5 and evaluates refusal behavior separately.

---

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Environment and dependencies | uv |
| Data validation | Pydantic |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding model | `intfloat/multilingual-e5-small` |
| Keyword retrieval | rank-bm25 |
| Vector operations | NumPy |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Reranking | CrossEncoder |
| Generation | Google Gemini API |
| Testing | pytest |

## Project Structure

```text
RAG-from-Scratch/
│
├── data/
│   ├── documents/
│   ├── guides/
│   ├── policies/
│   └── samples/
│
├── embeddings/
│   └── local.py
│
├── retrieval/
│   ├── __init__.py
│   ├── bm25.py
│   ├── filters.py
│   ├── hybrid.py
│   ├── neighbors.py
│   ├── query_rewriter.py
│   ├── reranker.py
│   └── vector.py
│
├── scripts/
│   ├── create_customer_guide.py
│   ├── create_scanned_manual.py
│   ├── create_scanned_pdf.py
│   ├── evaluate.py
│   ├── evaluate_generation.py
│   ├── evaluate_neighbor_context.py
│   ├── evaluate_v0.py
│   ├── evaluate_v1.py
│   ├── evaluate_v2.py
│   └── verify_corpus_ingestion.py
│
├── reports/
│   └── assignment-6/
│       ├── v0-baseline.json
│       ├── v1-hybrid.json
│       └── v2-reranking.json
│
├── docs/
│   └── assignment-6-report.md
│
├── tests/
│
├── chunk.py
├── cli.py
├── corpus.py
├── gemini.py
├── golden.json
├── ingest.py
├── load.py
├── pipeline.py
├── products.py
├── prompts.py
├── schemas.py
├── validation.py
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## Testing

The automated test suite currently passes:

```text
284 passed in 6.66s
```

The interactive CLI was also smoke-tested:

1. An in-scope return-policy question returned a grounded answer with four citations.
2. An out-of-scope FIFA question returned a refusal without citations.

Run the test suite:

```powershell
uv run python -m pytest
```

## Future Improvements

- Evaluate the individual contribution of query rewriting, neighbor-context expansion, and CrossEncoder reranking through controlled ablation experiments.
- Improve semantic citation-support evaluation.
- Benchmark chunk sizes, overlap, and retrieval parameters.
- Add a web interface or API layer.
- Expand the golden dataset with more difficult multi-part and exact-term questions.
- Evaluate OCR quality on additional scanned documents.
- Test retrieval performance on a larger and more diverse document collection.

---

## Setup and Usage

### Prerequisites

- Windows, macOS, or Linux.
- Python 3.13.
- uv package manager.
- A Gemini API key.

### 1. Clone the Repository

```powershell
git clone https://github.com/iftikharalideveloper/rag-from-scratch.git

cd rag-from-scratch
```

### 2. Install Dependencies

```powershell
uv sync
```

### 3. Configure Environment Variables

Create a local `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env` or expose your API key.

### 4. Run the CLI

```powershell
uv run python cli.py
```

Ask a question about TechMart. Type `exit` or `quit` to close the application.

### 5. Run Retrieval Evaluation

```powershell
uv run python scripts/evaluate.py
```

### 6. Run Generation Evaluation

```powershell
uv run python scripts/evaluate_generation.py
```

**Note:** Generation evaluation makes Gemini API requests. It may incur API usage and cost. Existing evaluation results are recorded separately; rerun only when you intentionally want to evaluate again.

### 7. Run Assignment 6 Retrieval Evaluations

```powershell
uv run python scripts/evaluate_v0.py
uv run python scripts/evaluate_v1.py
uv run python scripts/evaluate_v2.py
```

These scripts reproduce the three recorded retrieval configurations. Results may vary if the corpus, golden dataset, model configuration, or retrieval implementation changes.

---

## Author

**Iftikhar Ali**

**Demo:** [https://drive.google.com/file/d/1j-S_LdL97ryM28tYtEV3F1rVsPNGnOBA/view?usp=drive_link]

GitHub: https://github.com/iftikharalideveloper

Project repository: https://github.com/iftikharalideveloper/rag-from-scratch

Email: iftikharali.developer@gmail.com