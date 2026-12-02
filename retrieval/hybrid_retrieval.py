"""Combine dense and BM25 rankings with reciprocal-rank fusion."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Document]],
    rank_constant: int = 60,
) -> list[Document]:
    """Merge ranked result lists and remove duplicate passages."""
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")
    scores: dict[tuple[str, str], float] = {}
    documents: dict[tuple[str, str], Document] = {}
    for result_list in result_lists:
        for rank, document in enumerate(result_list, start=1):
            key = (
                str(document.metadata.get("source", "")),
                document.page_content,
            )
            documents.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + 1 / (rank_constant + rank)
    return [
        documents[key]
        for key in sorted(scores, key=lambda item: scores[item], reverse=True)
    ]


def hybrid_search(
    query: str,
    vectorstore: VectorStore,
    sparse_retriever: BaseRetriever,
    k: int = 5,
    rank_constant: int = 60,
) -> list[Document]:
    """Fuse dense and sparse search results for one query."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    dense_results = vectorstore.similarity_search(query, k=k)
    sparse_results = sparse_retriever.invoke(query)
    return reciprocal_rank_fusion(
        [dense_results, sparse_results],
        rank_constant=rank_constant,
    )[:k]
