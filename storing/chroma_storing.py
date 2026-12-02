"""Persist documents in a named local Chroma collection."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document

from core._llm import get_vectorstore


def store_in_chroma(
    documents: Sequence[Document],
    collection_name: str,
):
    """Create or replace a named Chroma collection."""
    if not documents:
        raise ValueError("At least one document is required to build Chroma.")
    return get_vectorstore(collection_name, docs=documents)
