"""Group text under Markdown or numbered section headings."""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_HEADING_PATTERN = re.compile(
    r"^(#{1,6}\s+.+|\d+(?:\.\d+)*\.?\s+.{1,120})$"
)


def chunk_by_headings(
    documents: Sequence[Document],
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Keep each heading with its section content when splitting."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[Document] = []
    for document in documents:
        active_heading: str | None = None
        section_lines: list[str] = []

        def flush_section() -> None:
            if not section_lines:
                return
            metadata = dict(document.metadata)
            metadata["type"] = "heading" if active_heading else metadata.get(
                "type", "paragraph"
            )
            if active_heading:
                metadata["heading"] = active_heading
            section = Document(
                page_content="\n".join(section_lines),
                metadata=metadata,
            )
            chunks.extend(splitter.split_documents([section]))
            section_lines.clear()

        for line in document.page_content.splitlines():
            stripped = line.strip()
            is_heading = bool(_HEADING_PATTERN.fullmatch(stripped))
            if is_heading or document.metadata.get("type") == "heading":
                flush_section()
                active_heading = stripped.lstrip("#").strip()
                if document.metadata.get("type") == "heading":
                    section_lines.append(stripped)
                    flush_section()
                    active_heading = stripped
                else:
                    section_lines.append(active_heading)
                continue
            if stripped:
                section_lines.append(stripped)
        flush_section()
    return chunks
