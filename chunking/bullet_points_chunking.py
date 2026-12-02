"""Group bullet points into size-bounded chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_BULLET_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def chunk_bullet_points(
    documents: Sequence[Document],
    chunk_size: int = 1000,
) -> list[Document]:
    """Keep adjacent list items together without splitting short points."""
    chunks: list[Document] = []
    for document in documents:
        groups: list[list[str]] = []
        current: list[str] = []
        current_size = 0
        for line in document.page_content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not _BULLET_PATTERN.match(stripped):
                if current:
                    groups.append(current)
                    current = []
                    current_size = 0
                groups.append([stripped])
                continue
            if current and current_size + len(stripped) + 1 > chunk_size:
                groups.append(current)
                current = []
                current_size = 0
            current.append(stripped)
            current_size += len(stripped) + 1
        if current:
            groups.append(current)

        for group in groups:
            metadata = dict(document.metadata)
            if all(_BULLET_PATTERN.match(line) for line in group):
                metadata["type"] = "bullet_point"
            content = "\n".join(group)
            if len(content) > chunk_size:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=0,
                )
                chunks.extend(
                    splitter.split_documents(
                        [Document(page_content=content, metadata=metadata)]
                    )
                )
            else:
                chunks.append(Document(page_content=content, metadata=metadata))
    return chunks
