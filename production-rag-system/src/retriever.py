"""
Hybrid Retriever Module
Combines BM25 keyword search + FAISS semantic search using Reciprocal Rank Fusion.
"""
import json
from typing import List, Dict, Tuple

from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class HybridRetriever:
    """Hybrid retrieval combining BM25 (keyword) and FAISS (semantic) search."""

    def __init__(
        self,
        vector_store_path: str = "data/vector_store",
        bm25_corpus_path: str = "data/bm25_corpus.json",
        top_k: int = 20,
        rrf_k: int = 60,
    ):
        self.top_k = top_k
        self.rrf_k = rrf_k

        # Load FAISS
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vector_store = FAISS.load_local(
            vector_store_path, embeddings, allow_dangerous_deserialization=True
        )

        # Load BM25 corpus
        with open(bm25_corpus_path, "r") as f:
            self.corpus = json.load(f)

        # Build BM25 index
        tokenized_corpus = [
            doc["content"].lower().split() for doc in self.corpus
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[Document, float]]:
        """Keyword-based BM25 search."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = Document(
                    page_content=self.corpus[idx]["content"],
                    metadata=self.corpus[idx]["metadata"],
                )
                results.append((doc, float(scores[idx])))

        return results

    def _faiss_search(self, query: str, top_k: int) -> List[Tuple[Document, float]]:
        """Semantic vector search via FAISS."""
        results = self.vector_store.similarity_search_with_score(query, k=top_k)
        # FAISS returns (doc, distance); lower distance = more similar
        return [(doc, 1.0 / (1.0 + score)) for doc, score in results]

    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Tuple[Document, float]],
        faiss_results: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float]]:
        """
        Reciprocal Rank Fusion (RRF) to combine ranked lists.
        RRF score = sum(1 / (k + rank_i)) across all lists.
        """
        doc_scores: Dict[str, Tuple[Document, float]] = {}

        for rank, (doc, _) in enumerate(bm25_results):
            doc_key = doc.metadata.get("chunk_id", doc.page_content[:50])
            rrf_score = 1.0 / (self.rrf_k + rank + 1)
            if doc_key in doc_scores:
                doc_scores[doc_key] = (doc, doc_scores[doc_key][1] + rrf_score)
            else:
                doc_scores[doc_key] = (doc, rrf_score)

        for rank, (doc, _) in enumerate(faiss_results):
            doc_key = doc.metadata.get("chunk_id", doc.page_content[:50])
            rrf_score = 1.0 / (self.rrf_k + rank + 1)
            if doc_key in doc_scores:
                doc_scores[doc_key] = (doc, doc_scores[doc_key][1] + rrf_score)
            else:
                doc_scores[doc_key] = (doc, rrf_score)

        # Sort by combined RRF score
        sorted_results = sorted(
            doc_scores.values(), key=lambda x: x[1], reverse=True
        )

        return sorted_results

    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Document, float]]:
        """
        Hybrid retrieval: BM25 + FAISS with Reciprocal Rank Fusion.

        Returns top-k documents with RRF scores.
        """
        k = top_k or self.top_k

        # Get results from both retrievers
        bm25_results = self._bm25_search(query, top_k=k)
        faiss_results = self._faiss_search(query, top_k=k)

        # Fuse rankings
        fused = self._reciprocal_rank_fusion(bm25_results, faiss_results)

        return fused[:k]
