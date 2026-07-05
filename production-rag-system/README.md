# Healthcare Policy RAG System with Evaluation & CI Gating

A production-ready Retrieval Augmented Generation system for healthcare policy documents, clinical guidelines, and compliance documentation. Features hybrid search (BM25 + FAISS vector), cross-encoder re-ranking, citation enforcement, automated faithfulness evaluation, and CI regression gating.

## Architecture

```
User Query
    │
    ▼
┌──────────────┐
│  FastAPI      │
│  Endpoint     │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────┐
│         Hybrid Retrieval             │
│  ┌────────────┐  ┌───────────────┐   │
│  │ BM25 Search│  │ FAISS Vector  │   │
│  │ (keyword)  │  │ (semantic)    │   │
│  └─────┬──────┘  └──────┬────────┘   │
│        └───────┬────────┘            │
│                ▼                     │
│     Reciprocal Rank Fusion           │
└────────────────┬─────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────┐
│     Cross-Encoder Re-Ranker          │
│  (sentence-transformers/cross-encoder│
│   ms-marco-MiniLM-L-6-v2)           │
└────────────────┬─────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────┐
│     Citation-Enforced Generation     │
│  ┌─────────────────────────────┐     │
│  │ Groq LLM (llama-3.1-8b)    │     │
│  │ + Versioned Prompt Config   │     │
│  │ + Citation Enforcement      │     │
│  │ + "I don't know" fallback   │     │
│  │ + Healthcare-safe responses │     │
│  └─────────────────────────────┘     │
└────────────────┬─────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────┐
│     Response Validation              │
│  - Citation grounding check          │
│  - Source paragraph references       │
│  - Confidence scoring                │
└──────────────────────────────────────┘
```

## Key Production Features

- **Healthcare Domain Focus**: Built for clinical guidelines, policy documents, formularies, and compliance documentation
- **Hybrid Retrieval**: BM25 keyword search + FAISS semantic search with Reciprocal Rank Fusion
- **Cross-Encoder Re-Ranking**: Re-scores retrieved chunks using query-document pair evaluation
- **Citation Enforcement**: System declines to answer when retrieved chunks don't support a response (critical for healthcare accuracy)
- **Versioned Prompts**: All prompts stored in YAML config with version tracking
- **Golden Eval Dataset**: 50+ manually verified QA pairs for offline evaluation
- **Faithfulness Scoring**: Automated evaluation measuring if claims are grounded in retrieved evidence
- **CI Regression Gating**: GitHub Actions pipeline that blocks merges when quality drops

## Tech Stack

| Component | Tool |
|---|---|
| Orchestration | LangChain / LangGraph |
| Vector Store | FAISS |
| Keyword Search | BM25 (rank-bm25) |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Re-Ranker | sentence-transformers cross-encoder |
| LLM | Groq (llama-3.1-8b-instant) |
| Evaluation | RAGAS + custom faithfulness scorer |
| API | FastAPI |
| Containerization | Docker |
| CI/CD | GitHub Actions |

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/SrilakshmiKokanti/healthcare-rag-system.git
cd healthcare-rag-system
pip install -r requirements.txt

# 2. Set environment variables
cp .env.example .env
# Edit .env with your GROQ_API_KEY

# 3. Ingest documents
python src/ingest.py --docs-dir data/documents/

# 4. Run the API
uvicorn src/api:app --reload --port 8000

# 5. Query the system
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the prior authorization requirements for MRI procedures?"}'
```

## Run Evaluation

```bash
# Run faithfulness evaluation against golden dataset
python eval/run_eval.py --dataset eval/golden_dataset.json

# Output: eval_results.json with per-question scores
```

## Docker

```bash
docker build -t healthcare-rag .
docker run -p 8000:8000 --env-file .env healthcare-rag
```

## Project Structure

```
healthcare-rag-system/
├── src/
│   ├── ingest.py              # Document ingestion & chunking
│   ├── retriever.py           # Hybrid retrieval (BM25 + FAISS + RRF)
│   ├── reranker.py            # Cross-encoder re-ranking
│   ├── generator.py           # Citation-enforced LLM generation
│   ├── pipeline.py            # LangGraph orchestration pipeline
│   └── api.py                 # FastAPI endpoints
├── configs/
│   └── prompts.yaml           # Versioned prompt templates
├── eval/
│   ├── golden_dataset.json    # Manually verified QA pairs
│   └── run_eval.py            # Faithfulness evaluation script
├── tests/
│   └── test_pipeline.py       # Unit tests
├── .github/
│   └── workflows/
│       └── eval_gate.yml      # CI regression gating
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## Evaluation Metrics

| Metric | Description | Threshold |
|---|---|---|
| Faithfulness | % of claims grounded in retrieved chunks | >= 0.80 |
| Citation Coverage | % of answers with valid source references | >= 0.85 |
| Answer Relevancy | Semantic similarity of answer to question | >= 0.75 |
| Context Precision | Relevance of retrieved chunks to question | >= 0.70 |
