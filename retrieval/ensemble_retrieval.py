"""Build a weighted ensemble from several retrievers."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.retrievers import BaseRetriever


def create_ensemble_retriever(
    retrievers: Sequence[BaseRetriever],
    weights: Sequence[float] | None = None,
) -> BaseRetriever:
    """Combine retrievers with normalized weights handled by LangChain."""
    if not retrievers:
        raise ValueError("At least one retriever is required for an ensemble.")
    if weights is not None:
        if len(weights) != len(retrievers):
            raise ValueError("weights must have one value per retriever.")
        if any(weight < 0 for weight in weights) or not any(weights):
            raise ValueError("weights must be non-negative with a positive sum.")
    try:
        from langchain.retrievers import EnsembleRetriever
    except ImportError as exc:
        raise RuntimeError(
            "Ensemble retrieval requires the LangChain retriever packages."
        ) from exc
    return EnsembleRetriever(
        retrievers=list(retrievers),
        weights=(
            list(weights)
            if weights is not None
            else [1 / len(retrievers)] * len(retrievers)
        ),
    )
