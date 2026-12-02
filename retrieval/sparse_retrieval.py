"""Keyword retrieval using BM25."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


def build_bm25_retriever(
    documents: Sequence[Document],
    k: int = 5,
) -> BaseRetriever:
    """Build an in-memory BM25 retriever from source documents."""
    if not documents:
        raise ValueError("At least one document is required for BM25.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    try:
        from langchain_community.retrievers import BM25Retriever
    except ImportError as exc:
        raise RuntimeError(
            "BM25 retrieval requires langchain-community and rank-bm25."
        ) from exc
    retriever = BM25Retriever.from_documents(list(documents))
    retriever.k = k
    return retriever
