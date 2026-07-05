"""
Citation-Enforced Generator Module
Generates answers grounded in retrieved evidence with explicit citations.
Declines to answer when evidence is insufficient.
"""
import os
import json
from typing import List, Dict, Any, Optional

import yaml
from langchain.schema import Document
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field


class CitedAnswer(BaseModel):
    """Structured response with citation tracking."""
    answer: str = Field(description="The generated answer with [Source N] citations")
    sources: List[Dict[str, Any]] = Field(description="Source chunks used")
    is_grounded: bool = Field(description="Whether the answer is fully grounded")
    confidence: float = Field(description="Confidence score 0.0 to 1.0")
    declined: bool = Field(default=False, description="True if system declined to answer")


class CitationEnforcedGenerator:
    """Generates grounded, cited answers using retrieved context."""

    def __init__(
        self,
        prompts_config_path: str = "configs/prompts.yaml",
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.1,
    ):
        # Load versioned prompts
        with open(prompts_config_path, "r") as f:
            self.prompts_config = yaml.safe_load(f)

        self.prompt_version = self.prompts_config["version"]
        self.system_prompt = self.prompts_config["rag_system_prompt"]["template"]

        # Initialize Groq LLM
        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    def _format_context(
        self, documents: List[Document]
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Format retrieved chunks as numbered context for the prompt."""
        context_parts = []
        sources = []

        for i, doc in enumerate(documents, 1):
            context_parts.append(
                f"[Source {i}]\n"
                f"File: {doc.metadata.get('source_file', 'unknown')}\n"
                f"Content: {doc.page_content}\n"
            )
            sources.append({
                "source_id": i,
                "file": doc.metadata.get("source_file", "unknown"),
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "content_preview": doc.page_content[:200],
            })

        return "\n---\n".join(context_parts), sources

    def _check_context_relevance(
        self, query: str, documents: List[Document]
    ) -> bool:
        """Quick check if any retrieved chunks are likely relevant to the query."""
        if not documents:
            return False

        # Simple heuristic: check if query terms appear in retrieved chunks
        query_terms = set(query.lower().split())
        stop_words = {"what", "how", "why", "when", "where", "is", "are", "the", "a", "an", "in", "of", "to", "for", "and", "or"}
        query_terms -= stop_words

        for doc in documents:
            content_lower = doc.page_content.lower()
            matching_terms = sum(1 for term in query_terms if term in content_lower)
            if matching_terms >= max(1, len(query_terms) * 0.3):
                return True

        return False

    def generate(
        self, query: str, documents: List[Document]
    ) -> CitedAnswer:
        """
        Generate a cited answer from retrieved documents.

        Citation Enforcement:
        - If retrieved chunks don't support an answer, the system declines
        - Every claim must reference a [Source N]
        - Confidence score reflects grounding quality
        """
        # Check if we have any relevant context
        if not self._check_context_relevance(query, documents):
            return CitedAnswer(
                answer="I cannot answer this question based on the available documents. The retrieved context does not contain relevant information for this query.",
                sources=[],
                is_grounded=True,
                confidence=0.0,
                declined=True,
            )

        # Format context
        context_str, sources = self._format_context(documents)

        # Build prompt from versioned config
        prompt = self.system_prompt.format(
            context=context_str,
            question=query,
        )

        # Generate response
        response = self.llm.invoke(prompt)
        answer_text = response.content

        # Validate citations exist in the answer
        has_citations = any(
            f"[Source {i}]" in answer_text for i in range(1, len(documents) + 1)
        )

        # Calculate grounding confidence
        cited_sources = []
        for i in range(1, len(documents) + 1):
            if f"[Source {i}]" in answer_text:
                cited_sources.append(i)

        confidence = len(cited_sources) / max(len(documents), 1) if has_citations else 0.3

        return CitedAnswer(
            answer=answer_text,
            sources=[s for s in sources if s["source_id"] in cited_sources] if cited_sources else sources[:3],
            is_grounded=has_citations,
            confidence=min(confidence, 1.0),
            declined=False,
        )
