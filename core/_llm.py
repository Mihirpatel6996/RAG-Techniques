"""Shared model, document, vector-store, and CLI helpers."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
_VARIANT_PATTERN = re.compile(r"[a-z][a-z0-9_]*\Z")
_SUPPORTED_SUFFIXES = {".md", ".rst", ".txt"}
_Result = TypeVar("_Result")

load_dotenv(ROOT / ".env")


def get_llm():
    """Return the configured Gemini chat model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to the project .env file."
        )
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0,
    )


def get_embeddings():
    """Use Google embeddings when configured and local Hugging Face otherwise."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key,
        )

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face embeddings are optional. Install them with "
            "'python -m pip install -r requirements-huggingface.txt'."
        ) from exc

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_db_path(variant_name: str) -> Path:
    """Return the isolated database path for a RAG variant."""
    if not _VARIANT_PATTERN.fullmatch(variant_name):
        raise ValueError(
            "Variant names must start with a lowercase letter and contain "
            "only lowercase letters, digits, and underscores."
        )
    return ROOT.parent / "db" / f"{variant_name}_db"


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load Markdown, reStructuredText, and text files from the data folder."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path.relative_to(data_dir)),
                            "type": "paragraph",
                        },
                    )
                )

    if not documents:
        raise FileNotFoundError(
            f"No .md, .rst, or .txt documents found in {data_dir}."
        )
    return documents


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split source documents into retrieval-sized chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(list(documents))


def reset_variant_db(variant_name: str) -> Path:
    """Remove only the selected variant's database before rebuilding it."""
    db_path = get_db_path(variant_name)
    if db_path.exists():
        shutil.rmtree(db_path)
    db_path.mkdir(parents=True, exist_ok=True)
    return db_path


def get_vectorstore(variant_name: str, docs: Sequence[Document] | None = None):
    """Open a variant's Chroma index or replace it with supplied documents."""
    from langchain_chroma import Chroma

    db_path = get_db_path(variant_name)
    embeddings = get_embeddings()
    if docs is not None:
        reset_variant_db(variant_name)
        return Chroma.from_documents(
            documents=list(docs),
            embedding=embeddings,
            collection_name=variant_name,
            persist_directory=str(db_path),
        )
    return Chroma(
        collection_name=variant_name,
        embedding_function=embeddings,
        persist_directory=str(db_path),
    )


def load_or_build_vectorstore(variant_name: str, rebuild: bool = False):
    """Load a ready index or rebuild it from the shared document folder."""
    db_path = get_db_path(variant_name)
    if rebuild:
        return get_vectorstore(
            variant_name,
            split_documents(load_documents()),
        )
    if not (db_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"No index exists for '{variant_name}'. Run with --rebuild first."
        )
    return get_vectorstore(variant_name)


def run_cli(run: Callable[[str, bool], _Result]) -> None:
    """Run a technique from its module command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="Question to answer.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recreate this technique's index from the data folder.",
    )
    arguments = parser.parse_args()
    result = run(arguments.query, arguments.rebuild)
    print(result)
