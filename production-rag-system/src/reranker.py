"""
Cross-Encoder Re-Ranker Module
Re-scores retrieved chunks using a cross-encoder that evaluates
query-document pairs together for dramatically improved precision.
"""
from typing import List, Tuple

from langchain.schema import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Re-ranks retrieved documents using cross-encoder scoring."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
    ):
        self.model = CrossEncoder(model_name)
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        documents: List[Tuple[Document, float]],
        top_k: int = None,
    ) -> List[Tuple[Document, float]]:
        """
        Re-rank documents using cross-encoder.

        The cross-encoder evaluates (query, document) pairs jointly,
        which gives much more accurate relevance scores than bi-encoder
        similarity alone.

        Args:
            query: User question
            documents: List of (Document, initial_score) tuples
            top_k: Number of top results to return

        Returns:
            Re-ranked list of (Document, cross_encoder_score) tuples
        """
        k = top_k or self.top_k

        if not documents:
            return []

        # Prepare query-document pairs for cross-encoder
        pairs = [(query, doc.page_content) for doc, _ in documents]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Combine documents with new scores
        scored_docs = [
            (doc, float(score))
            for (doc, _), score in zip(documents, scores)
        ]

        # Sort by cross-encoder score (higher = more relevant)
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:k]
