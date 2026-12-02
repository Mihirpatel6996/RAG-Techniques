"""Route supported files to their format-specific document loaders."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from ingestion.docx_ingestion import ingest_docx
from ingestion.excel_tabular_ingestion import ingest_spreadsheet
from ingestion.image_ingestion import ingest_image
from ingestion.pdf_ingestion import ingest_pdf

_IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
_SPREADSHEET_SUFFIXES = {".csv", ".xls", ".xlsm", ".xlsx"}
_TEXT_SUFFIXES = {".md", ".rst", ".txt"}
_SUPPORTED_SUFFIXES = (
    _IMAGE_SUFFIXES
    | _SPREADSHEET_SUFFIXES
    | _TEXT_SUFFIXES
    | {".docx", ".pdf"}
)


def ingest_file(path: str | Path) -> list[Document]:
    """Load one supported file and reject unknown file types explicitly."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source_path}")
    if suffix == ".pdf":
        return ingest_pdf(source_path)
    if suffix in _IMAGE_SUFFIXES:
        return ingest_image(source_path)
    if suffix in _SPREADSHEET_SUFFIXES:
        return ingest_spreadsheet(source_path)
    if suffix == ".docx":
        return ingest_docx(source_path)
    if suffix in _TEXT_SUFFIXES:
        text = source_path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={"source": str(source_path), "type": "paragraph"},
            )
        ]
    raise ValueError(f"Unsupported document type: {suffix or '(no extension)'}")


def ingest_directory(path: str | Path) -> list[Document]:
    """Load supported files recursively from a directory."""
    source_dir = Path(path)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    documents: list[Document] = []
    for source_path in sorted(source_dir.rglob("*")):
        if source_path.is_file() and source_path.suffix.lower() in _SUPPORTED_SUFFIXES:
            documents.extend(ingest_file(source_path))
    return documents
