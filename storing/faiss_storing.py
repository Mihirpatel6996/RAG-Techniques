"""Save and load local FAISS vector indexes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document

from core._llm import get_embeddings


def store_in_faiss(
    documents: Sequence[Document],
    persist_directory: str | Path,
):
    """Build a FAISS index and save it under the requested directory."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError as exc:
        raise RuntimeError(
            "FAISS storage requires langchain-community and faiss-cpu."
        ) from exc

    if not documents:
        raise ValueError("At least one document is required to build FAISS.")
    directory = Path(persist_directory)
    directory.mkdir(parents=True, exist_ok=True)
    for index_file in (directory / "index.faiss", directory / "index.pkl"):
        if index_file.is_file():
            index_file.unlink()
    vectorstore = FAISS.from_documents(
        documents=list(documents),
        embedding=get_embeddings(),
    )
    vectorstore.save_local(str(directory))
    return vectorstore


def load_faiss_store(persist_directory: str | Path):
    """Load a previously saved local FAISS index."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError as exc:
        raise RuntimeError(
            "FAISS storage requires langchain-community and faiss-cpu."
        ) from exc

    directory = Path(persist_directory)
    if not (directory / "index.faiss").is_file():
        raise FileNotFoundError(f"No FAISS index exists in {directory}.")
    return FAISS.load_local(
        str(directory),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
