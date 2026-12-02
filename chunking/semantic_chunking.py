"""Create chunks from semantic shifts between adjacent paragraphs."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document

from core._llm import get_embeddings
from chunking.paragraph_chunking import chunk_paragraphs


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return dot_product / (left_norm * right_norm)


def chunk_semantically(
    documents: Sequence[Document],
    similarity_threshold: float = 0.72,
    chunk_size: int = 1200,
) -> list[Document]:
    """Break documents where adjacent paragraph meaning changes sharply."""
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1.")

    embeddings = get_embeddings()
    output: list[Document] = []
    for document in documents:
        paragraphs = [
            paragraph.strip()
            for paragraph in document.page_content.split("\n\n")
            if paragraph.strip()
        ]
        if len(paragraphs) < 2:
            output.extend(
                chunk_paragraphs(
                    [document],
                    chunk_size=chunk_size,
                    chunk_overlap=0,
                )
            )
            continue

        vectors = embeddings.embed_documents(paragraphs)
        groups: list[list[str]] = [[paragraphs[0]]]
        for index in range(1, len(paragraphs)):
            previous_similarity = _cosine_similarity(
                vectors[index - 1],
                vectors[index],
            )
            current_size = sum(len(part) for part in groups[-1])
            if (
                previous_similarity < similarity_threshold
                or current_size + len(paragraphs[index]) > chunk_size
            ):
                groups.append([paragraphs[index]])
            else:
                groups[-1].append(paragraphs[index])

        for group in groups:
            semantic_chunk = Document(
                page_content="\n\n".join(group),
                metadata=dict(document.metadata),
            )
            output.extend(
                chunk_paragraphs(
                    [semantic_chunk],
                    chunk_size=chunk_size,
                    chunk_overlap=0,
                )
            )
    return output
