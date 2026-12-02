"""Load CSV and spreadsheet data as table and row documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def _value_text(value: Any) -> str:
    """Convert spreadsheet values to readable, stable text."""
    if value is None:
        return ""
    import pandas as pd

    if pd.isna(value):
        return ""
    return str(value).strip()


def _documents_for_frame(
    frame: Any,
    source: str,
    sheet_name: str,
) -> list[Document]:
    columns = [str(column) for column in frame.columns]
    documents = [
        Document(
            page_content="Columns: " + " | ".join(columns),
            metadata={
                "source": source,
                "sheet": sheet_name,
                "type": "table",
            },
        )
    ]
    for row_number, values in enumerate(frame.itertuples(index=False, name=None), 1):
        cells = []
        for column, value in zip(columns, values):
            text = _value_text(value)
            if text:
                cells.append(f"{column}: {text}")
        if cells:
            documents.append(
                Document(
                    page_content=" | ".join(cells),
                    metadata={
                        "source": source,
                        "sheet": sheet_name,
                        "row": row_number,
                        "type": "table_row",
                    },
                )
            )
    return documents


def ingest_spreadsheet(path: str | Path) -> list[Document]:
    """Load a CSV or Excel workbook using pandas."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Spreadsheet ingestion requires pandas. Install project requirements."
        ) from exc

    source_path = Path(path)
    if source_path.suffix.lower() == ".csv":
        sheets = {"CSV": pd.read_csv(source_path)}
    else:
        sheets = pd.read_excel(source_path, sheet_name=None)

    documents: list[Document] = []
    for sheet_name, frame in sheets.items():
        documents.extend(
            _documents_for_frame(frame, str(source_path), str(sheet_name))
        )
    return documents
