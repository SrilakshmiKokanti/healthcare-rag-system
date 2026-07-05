"""
LangGraph Orchestration Pipeline
Connects retrieval -> re-ranking -> generation with full tracing.
"""
import time
from typing import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph, END
from langchain.schema import Document

from src.retriever import HybridRetriever
from src.reranker import CrossEncoderReranker
from src.generator import CitationEnforcedGenerator, CitedAnswer


class PipelineState(TypedDict):
    """State that flows through the RAG pipeline."""
    query: str
    retrieved_docs: List[Document]
    retrieved_scores: List[float]
    reranked_docs: List[Document]
    reranked_scores: List[float]
    answer: CitedAnswer
    trace: Dict[str, Any]


class RAGPipeline:
    """Production RAG pipeline with hybrid retrieval, re-ranking, and citation enforcement."""

    def __init__(
        self,
        vector_store_path: str = "data/vector_store",
        bm25_corpus_path: str = "data/bm25_corpus.json",
        prompts_config_path: str = "configs/prompts.yaml",
        retrieval_top_k: int = 20,
        rerank_top_k: int = 5,
    ):
        self.retriever = HybridRetriever(
            vector_store_path=vector_store_path,
            bm25_corpus_path=bm25_corpus_path,
            top_k=retrieval_top_k,
        )
        self.reranker = CrossEncoderReranker(top_k=rerank_top_k)
        self.generator = CitationEnforcedGenerator(
            prompts_config_path=prompts_config_path
        )

        # Build LangGraph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph pipeline."""
        workflow = StateGraph(PipelineState)

        # Add nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("rerank", self._rerank_node)
        workflow.add_node("generate", self._generate_node)

        # Define edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def _retrieve_node(self, state: PipelineState) -> dict:
        """Hybrid retrieval: BM25 + FAISS with RRF."""
        start = time.time()

        results = self.retriever.retrieve(state["query"])
        docs = [doc for doc, _ in results]
        scores = [score for _, score in results]

        elapsed = time.time() - start

        trace = state.get("trace", {})
        trace["retrieval"] = {
            "num_results": len(docs),
            "latency_ms": round(elapsed * 1000, 2),
            "top_scores": [round(s, 4) for s in scores[:5]],
        }

        return {
            "retrieved_docs": docs,
            "retrieved_scores": scores,
            "trace": trace,
        }

    def _rerank_node(self, state: PipelineState) -> dict:
        """Cross-encoder re-ranking of retrieved chunks."""
        start = time.time()

        doc_score_pairs = list(zip(
            state["retrieved_docs"], state["retrieved_scores"]
        ))
        reranked = self.reranker.rerank(state["query"], doc_score_pairs)

        docs = [doc for doc, _ in reranked]
        scores = [score for _, score in reranked]

        elapsed = time.time() - start

        trace = state.get("trace", {})
        trace["reranking"] = {
            "input_count": len(state["retrieved_docs"]),
            "output_count": len(docs),
            "latency_ms": round(elapsed * 1000, 2),
            "top_scores": [round(s, 4) for s in scores[:5]],
        }

        return {
            "reranked_docs": docs,
            "reranked_scores": scores,
            "trace": trace,
        }

    def _generate_node(self, state: PipelineState) -> dict:
        """Citation-enforced answer generation."""
        start = time.time()

        answer = self.generator.generate(
            state["query"], state["reranked_docs"]
        )

        elapsed = time.time() - start

        trace = state.get("trace", {})
        trace["generation"] = {
            "latency_ms": round(elapsed * 1000, 2),
            "is_grounded": answer.is_grounded,
            "confidence": answer.confidence,
            "declined": answer.declined,
            "num_sources_cited": len(answer.sources),
            "prompt_version": self.generator.prompt_version,
        }

        return {
            "answer": answer,
            "trace": trace,
        }

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run the full RAG pipeline.

        Returns:
            Dict with answer, sources, trace, and metadata.
        """
        start = time.time()

        initial_state: PipelineState = {
            "query": question,
            "retrieved_docs": [],
            "retrieved_scores": [],
            "reranked_docs": [],
            "reranked_scores": [],
            "answer": None,
            "trace": {"query": question},
        }

        result = self.graph.invoke(initial_state)

        total_elapsed = time.time() - start
        result["trace"]["total_latency_ms"] = round(total_elapsed * 1000, 2)

        answer: CitedAnswer = result["answer"]

        return {
            "question": question,
            "answer": answer.answer,
            "sources": answer.sources,
            "is_grounded": answer.is_grounded,
            "confidence": answer.confidence,
            "declined": answer.declined,
            "trace": result["trace"],
        }
