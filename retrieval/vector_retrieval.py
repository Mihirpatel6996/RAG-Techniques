"""Dense vector similarity search helpers."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


def vector_search(
    query: str,
    vectorstore: VectorStore,
    k: int = 5,
    filter: dict | None = None,
) -> list[Document]:
    """Run similarity search, optionally filtering on document metadata."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    search_kwargs: dict[str, object] = {"k": k}
    if filter is not None:
        search_kwargs["filter"] = filter
    return vectorstore.similarity_search(query, **search_kwargs)
