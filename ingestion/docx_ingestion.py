"""Extract headings, paragraphs, bullet points, and tables from DOCX files."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document


def ingest_docx(path: str | Path) -> list[Document]:
    """Load DOCX blocks while preserving their source structure."""
    try:
        from docx import Document as WordDocument
    except ImportError as exc:
        raise RuntimeError(
            "DOCX ingestion requires python-docx. Install project requirements."
        ) from exc

    docx_path = Path(path)
    word_document = WordDocument(str(docx_path))
    documents: list[Document] = []
    for paragraph_number, paragraph in enumerate(word_document.paragraphs, start=1):
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style else ""
        if style_name.startswith("Heading"):
            block_type = "heading"
        elif "List" in style_name or style_name.startswith("Bullet"):
            block_type = "bullet_point"
        else:
            block_type = "paragraph"
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(docx_path),
                    "paragraph": paragraph_number,
                    "type": block_type,
                    **({"style": style_name} if style_name else {}),
                },
            )
        )

    for table_number, table in enumerate(word_document.tables, start=1):
        rows = [
            [cell.text.strip() for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            continue
        documents.append(
            Document(
                page_content="\n".join(" | ".join(row) for row in rows),
                metadata={
                    "source": str(docx_path),
                    "table": table_number,
                    "type": "table",
                },
            )
        )
        for row_number, row in enumerate(rows, start=1):
            if any(row):
                documents.append(
                    Document(
                        page_content=" | ".join(row),
                        metadata={
                            "source": str(docx_path),
                            "table": table_number,
                            "row": row_number,
                            "type": "table_row",
                        },
                    )
                )
    return documents
