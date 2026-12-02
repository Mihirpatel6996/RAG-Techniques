"""Persist document embeddings in a local or remote Qdrant collection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document

from core._llm import get_embeddings


def _qdrant_types():
    try:
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
        from qdrant_client import models
    except ImportError as exc:
        raise RuntimeError(
            "Qdrant storage requires langchain-qdrant and qdrant-client."
        ) from exc
    return QdrantVectorStore, QdrantClient, models


def store_in_qdrant(
    documents: Sequence[Document],
    collection_name: str,
    path: str | Path,
):
    """Create a persistent local Qdrant collection from documents."""
    if not documents:
        raise ValueError("At least one document is required to build Qdrant.")
    qdrant_store, qdrant_client, models = _qdrant_types()
    client = qdrant_client(path=str(path))
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    embeddings = get_embeddings()
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=len(embeddings.embed_query("dimension probe")),
            distance=models.Distance.COSINE,
        ),
    )
    vectorstore = qdrant_store(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    vectorstore.add_documents(list(documents))
    return vectorstore


def load_qdrant_store(collection_name: str, path: str | Path):
    """Open an existing persistent local Qdrant collection."""
    qdrant_store, qdrant_client, _ = _qdrant_types()
    client = qdrant_client(path=str(path))
    if not client.collection_exists(collection_name):
        raise FileNotFoundError(
            f"Qdrant collection '{collection_name}' does not exist in {path}."
        )
    return qdrant_store(
        client=client,
        collection_name=collection_name,
        embedding=get_embeddings(),
    )
