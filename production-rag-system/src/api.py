"""
FastAPI Application
Production API endpoints for the RAG system.
"""
import os
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(
    title="Healthcare Policy RAG System",
    description="Production-grade RAG for healthcare policy documents with hybrid retrieval, cross-encoder re-ranking, and citation enforcement",
    version="1.0.0",
)

# Lazy initialization
_pipeline = None


def get_pipeline():
    """Lazy-load the pipeline (models load once on first request)."""
    global _pipeline
    if _pipeline is None:
        from src.pipeline import RAGPipeline
        _pipeline = RAGPipeline()
    return _pipeline


# --- Request / Response Models ---

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="The question to answer")
    include_trace: bool = Field(default=False, description="Include pipeline trace in response")


class SourceInfo(BaseModel):
    source_id: int
    file: str
    chunk_id: str
    content_preview: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceInfo]
    is_grounded: bool
    confidence: float
    declined: bool
    trace: Optional[dict] = None


# --- Endpoints ---

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "groq_api_configured": bool(os.getenv("GROQ_API_KEY")),
    }


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Query the RAG system.

    The system will:
    1. Retrieve relevant chunks via hybrid search (BM25 + FAISS)
    2. Re-rank using cross-encoder
    3. Generate a cited answer
    4. Decline if evidence is insufficient
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.query(request.question)

        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=[SourceInfo(**s) for s in result["sources"]],
            is_grounded=result["is_grounded"],
            confidence=result["confidence"],
            declined=result["declined"],
            trace=result["trace"] if request.include_trace else None,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Vector store not initialized. Run 'python src/ingest.py' first.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
def get_metrics():
    """Basic system metrics endpoint."""
    return {
        "pipeline_loaded": _pipeline is not None,
        "prompt_version": _pipeline.generator.prompt_version if _pipeline else None,
    }
