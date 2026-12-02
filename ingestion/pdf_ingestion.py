"""Extract paragraph and table content from PDF documents."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document

_HEADING_PATTERN = re.compile(
    r"^(?:#{1,6}\s+|\d+(?:\.\d+)*\.?\s+)[^\n]{1,120}$"
)


def _append_text_blocks(
    text: str,
    source: str,
    page_number: int,
    documents: list[Document],
    document_title: str | None,
) -> None:
    current_heading: str | None = None
    paragraphs: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            if paragraphs:
                documents.append(
                    Document(
                        page_content="\n".join(paragraphs),
                        metadata={
                            "source": source,
                            "page": page_number,
                            "type": "paragraph",
                            **(
                                {"document_title": document_title}
                                if document_title
                                else {}
                            ),
                            **(
                                {"heading": current_heading}
                                if current_heading
                                else {}
                            ),
                        },
                    )
                )
                paragraphs = []
            continue
        if _HEADING_PATTERN.fullmatch(line):
            if paragraphs:
                documents.append(
                    Document(
                        page_content="\n".join(paragraphs),
                        metadata={
                            "source": source,
                            "page": page_number,
                            "type": "paragraph",
                            **(
                                {"heading": current_heading}
                                if current_heading
                                else {}
                            ),
                        },
                    )
                )
                paragraphs = []
            current_heading = line.lstrip("#").strip()
            documents.append(
                Document(
                    page_content=current_heading,
                    metadata={
                        "source": source,
                        "page": page_number,
                        "type": "heading",
                        **(
                            {"document_title": document_title}
                            if document_title
                            else {}
                        ),
                    },
                )
            )
        else:
            paragraphs.append(line)
    if paragraphs:
        documents.append(
            Document(
                page_content="\n".join(paragraphs),
                metadata={
                    "source": source,
                    "page": page_number,
                    "type": "paragraph",
                    **(
                        {"document_title": document_title}
                        if document_title
                        else {}
                    ),
                    **({"heading": current_heading} if current_heading else {}),
                },
            )
        )


def ingest_pdf(path: str | Path) -> list[Document]:
    """Load PDF text and tables, retaining page and source metadata."""
    try:
        import pdfplumber
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF ingestion requires pypdf and pdfplumber. "
            "Install project requirements."
        ) from exc

    pdf_path = Path(path)
    with pdf_path.open("rb") as pdf_file:
        pdf_info = PdfReader(pdf_file, strict=False).metadata
        document_title = str(pdf_info.title) if pdf_info and pdf_info.title else None
    documents: list[Document] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                _append_text_blocks(
                    text,
                    str(pdf_path),
                    page_number,
                    documents,
                    document_title,
                )
            for table_number, table in enumerate(page.extract_tables(), start=1):
                rows = [
                    [cell.strip() if cell else "" for cell in row]
                    for row in table
                    if row and any(cell and cell.strip() for cell in row)
                ]
                if not rows:
                    continue
                table_text = "\n".join(" | ".join(row) for row in rows)
                documents.append(
                    Document(
                        page_content=table_text,
                        metadata={
                            "source": str(pdf_path),
                            "page": page_number,
                            "table": table_number,
                            "type": "table",
                            **(
                                {"document_title": document_title}
                                if document_title
                                else {}
                            ),
                        },
                    )
                )
    return documents
