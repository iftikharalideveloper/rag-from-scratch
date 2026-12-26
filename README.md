# TechMart RAG — From Scratch

A document-grounded Retrieval-Augmented Generation (RAG) system for **TechMart**, a fictional Pakistani electronics e-commerce store.

TechMart RAG answers questions about products, policies, buying guides, troubleshooting, and customer documentation using a custom retrieval pipeline. It combines keyword and semantic retrieval, Reciprocal Rank Fusion (RRF), CrossEncoder reranking, and structured Gemini responses with citation validation.

**Demo:** [Add project demo video link here]

## Evaluation Results

### Retrieval Evaluation

Evaluated against a frozen, human-written dataset of 20 questions.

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

## Architecture

### Retrieval and Generation Pipeline

```mermaid
flowchart TD
    A[User Query] --> B[Query Rewriting]
    B --> C1[BM25 Retrieval]
    B --> C2[Vector Retrieval]
    C1 --> D[Reciprocal Rank Fusion]
    C2 --> D
    D --> E{Optional Metadata Filters}
    E --> F[CrossEncoder Reranking]
    F --> G[Top-K Context Chunks]
    G --> H[Gemini Structured Generation]
    H --> I[Pydantic Response Validation]
    I --> J[Citation Validation]
    J --> K[CLI Answer or Refusal]
```

### Ingestion Pipeline

```mermaid
flowchart TD
    A[Source Files] --> B1[Markdown and Text]
    A --> B2[Digital PDF]
    A --> B3[Scanned PDF]
    A --> B4[Product JSON]

    B1 --> C[Load and Extract]
    B2 --> C
    B3 --> D[OCR Fallback]
    D --> C

    B4 --> E[Product Validation and Transformation]

    C --> F[Metadata-Aware Chunking]
    E --> F

    F --> G[102 Corpus Chunks]

    G --> H1[BM25 Keyword Index]
    G --> H2[Local Embedding Model]
    H2 --> H3[Vector Search Index]
```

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
- CrossEncoder reranking.
- Deterministic query rewriting for selected terminology.
- Structured Gemini responses validated with Pydantic.
- Citation validation against retrieved context.
- Explicit refusal when the available context does not support an answer.
- Interactive command-line interface.
- Frozen golden evaluation dataset and Recall@5 evaluation scripts.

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

Reciprocal Rank Fusion combines both ranked result lists before reranking.

### Local Embeddings and Reranking

Embedding and reranking models run locally on CPU. This avoids a separate paid embedding API dependency, at the cost of local memory and processing requirements.

### Grounded Generation

Gemini receives retrieved context and is instructed to answer using that context. The response follows a structured Pydantic schema.

Citation validation ensures returned citation IDs belong to the retrieved context. It does not independently prove that every factual claim is semantically supported; that remains an important evaluation consideration.

### Refusal Behavior

When the context does not contain the requested information, the system should refuse rather than invent an answer. Refusal responses contain no citations.

### Evaluation Discipline

The golden dataset is frozen and committed as `golden.json`. Retrieval evaluation excludes must-refuse questions from Recall@5 and evaluates refusal behavior separately.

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
│   └── verify_corpus_ingestion.py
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

- Evaluate neighbor-context retrieval against the baseline.
- Improve semantic citation-support evaluation.
- Benchmark chunk sizes, overlap, and retrieval parameters.
- Add a web interface or API layer.
- Expand the golden dataset with more difficult multi-part and exact-term questions.
- Evaluate OCR quality on additional scanned documents.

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

---

## Author

**Iftikhar Ali**

GitHub: https://github.com/iftikharalideveloper

Project repository: https://github.com/iftikharalideveloper/rag-from-scratch