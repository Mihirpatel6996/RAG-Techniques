"""Create a contextual compression retriever."""

from __future__ import annotations

from langchain_core.language_models import BaseLanguageModel
from langchain_core.retrievers import BaseRetriever


def create_compression_retriever(
    base_retriever: BaseRetriever,
    llm: BaseLanguageModel,
) -> BaseRetriever:
    """Extract query-relevant passages from documents returned by a retriever."""
    try:
        from langchain.retrievers import ContextualCompressionRetriever
        from langchain.retrievers.document_compressors import LLMChainExtractor
    except ImportError as exc:
        raise RuntimeError(
            "Contextual compression requires the LangChain retriever packages."
        ) from exc

    return ContextualCompressionRetriever(
        base_compressor=LLMChainExtractor.from_llm(llm),
        base_retriever=base_retriever,
    )
