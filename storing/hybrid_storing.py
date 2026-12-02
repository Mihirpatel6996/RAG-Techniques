"""Combine a dense vector store with a sparse BM25 retriever."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore

from retrieval.hybrid_retrieval import reciprocal_rank_fusion
from retrieval.sparse_retrieval import build_bm25_retriever


@dataclass
class HybridStore:
    """Expose dense and sparse search as one reciprocal-rank search."""

    vectorstore: VectorStore
    sparse_retriever: BaseRetriever

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        """Return deduplicated results ranked across both search methods."""
        dense_results = self.vectorstore.similarity_search(query, k=k)
        sparse_results = self.sparse_retriever.invoke(query)
        return reciprocal_rank_fusion(
            [dense_results[:k], sparse_results[:k]]
        )[:k]


def create_hybrid_store(
    documents: Sequence[Document],
    vectorstore: VectorStore,
    sparse_k: int = 5,
) -> HybridStore:
    """Pair a dense vector store with BM25 over the same source documents."""
    if not documents:
        raise ValueError("At least one document is required for hybrid search.")
    return HybridStore(
        vectorstore=vectorstore,
        sparse_retriever=build_bm25_retriever(documents, k=sparse_k),
    )
