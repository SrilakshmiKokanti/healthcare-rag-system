"""
Document Ingestion & Chunking Module
Handles PDF/Markdown/Text ingestion with configurable chunking strategy.
"""
import os
import json
import hashlib
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document


CHUNK_SIZE = 600  # ~500-800 tokens
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents(docs_dir: str) -> List[Document]:
    """Load documents from directory. Supports PDF, Markdown, and Text files."""
    documents = []
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    loaders_map = {
        ".pdf": PyPDFLoader,
        ".md": UnstructuredMarkdownLoader,
        ".txt": TextLoader,
    }

    for file_path in docs_path.rglob("*"):
        suffix = file_path.suffix.lower()
        if suffix in loaders_map:
            try:
                loader = loaders_map[suffix](str(file_path))
                docs = loader.load()
                # Add source metadata
                for doc in docs:
                    doc.metadata["source_file"] = file_path.name
                    doc.metadata["file_type"] = suffix
                    doc.metadata["doc_id"] = hashlib.md5(
                        doc.page_content.encode()
                    ).hexdigest()[:12]
                documents.extend(docs)
                print(f"  Loaded: {file_path.name} ({len(docs)} pages/sections)")
            except Exception as e:
                print(f"  Error loading {file_path.name}: {e}")

    print(f"\nTotal documents loaded: {len(documents)}")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks with overlap for context preservation."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Add chunk index metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{i:04d}"
        chunk.metadata["chunk_index"] = i

    print(f"Total chunks created: {len(chunks)}")
    print(f"Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks


def build_vector_store(
    chunks: List[Document],
    persist_dir: str = "data/vector_store",
) -> FAISS:
    """Build and persist FAISS vector store from document chunks."""
    print(f"\nBuilding vector store with {len(chunks)} chunks...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vector_store = FAISS.from_documents(chunks, embeddings)

    # Persist to disk
    os.makedirs(persist_dir, exist_ok=True)
    vector_store.save_local(persist_dir)
    print(f"Vector store saved to: {persist_dir}")

    return vector_store


def load_vector_store(persist_dir: str = "data/vector_store") -> FAISS:
    """Load persisted FAISS vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.load_local(
        persist_dir, embeddings, allow_dangerous_deserialization=True
    )


def save_chunks_for_bm25(chunks: List[Document], path: str = "data/bm25_corpus.json"):
    """Save chunks metadata for BM25 index building."""
    corpus = []
    for chunk in chunks:
        corpus.append({
            "content": chunk.page_content,
            "metadata": chunk.metadata,
        })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(corpus, f, indent=2)
    print(f"BM25 corpus saved to: {path}")


def ingest_pipeline(docs_dir: str = "data/documents"):
    """Full ingestion pipeline: load -> chunk -> store."""
    print("=" * 60)
    print("DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    # Load
    print("\n[1/4] Loading documents...")
    documents = load_documents(docs_dir)

    if not documents:
        print("No documents found. Add PDF/MD/TXT files to data/documents/")
        return

    # Chunk
    print("\n[2/4] Chunking documents...")
    chunks = chunk_documents(documents)

    # Build vector store
    print("\n[3/4] Building FAISS vector store...")
    build_vector_store(chunks)

    # Save BM25 corpus
    print("\n[4/4] Saving BM25 corpus...")
    save_chunks_for_bm25(chunks)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents into RAG system")
    parser.add_argument(
        "--docs-dir", type=str, default="data/documents",
        help="Path to documents directory"
    )
    args = parser.parse_args()
    ingest_pipeline(args.docs_dir)
