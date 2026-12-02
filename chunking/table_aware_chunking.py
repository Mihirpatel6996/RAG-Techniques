"""Split tables by rows while keeping row metadata intact."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_tables(
    documents: Sequence[Document],
    chunk_size: int = 1200,
) -> list[Document]:
    """Group table rows without cutting across row boundaries."""
    chunks: list[Document] = []
    for document in documents:
        if document.metadata.get("type") not in {"table", "table_row"}:
            chunks.append(document)
            continue
        lines = [
            line.strip()
            for line in document.page_content.splitlines()
            if line.strip()
        ]
        if not lines:
            continue
        if document.metadata.get("type") == "table":
            header, rows = lines[0], lines[1:]
            groups = [[header]]
            current_size = len(header)
            for row in rows:
                if len(groups[-1]) > 1 and current_size + len(row) + 1 > chunk_size:
                    groups.append([header])
                    current_size = len(header)
                groups[-1].append(row)
                current_size += len(row) + 1
        else:
            groups = [lines]

        for group in groups:
            metadata = dict(document.metadata)
            metadata["type"] = document.metadata.get("type", "table")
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
