"""Extract image text with OCR and Gemini vision."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from core._llm import get_llm


def ingest_image(path: str | Path) -> list[Document]:
    """Combine local OCR text with a Gemini vision description."""
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "Image ingestion requires pytesseract and Pillow. "
            "Install project requirements and the Tesseract executable."
        ) from exc

    image_path = Path(path)
    ocr_text = pytesseract.image_to_string(str(image_path)).strip()
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
    image_url = f"data:{mime_type};base64,{encoded_image}"
    response = get_llm().invoke(
        [
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": "Describe this image and transcribe any visible text.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ]
            )
        ]
    )
    vision_text = str(response.content).strip()
    content = "\n\n".join(
        part
        for part in (
            f"OCR:\n{ocr_text}" if ocr_text else "",
            f"Vision:\n{vision_text}" if vision_text else "",
        )
        if part
    )
    if not content:
        return []
    return [
        Document(
            page_content=content,
            metadata={"source": str(image_path), "type": "image_ocr"},
        )
    ]
