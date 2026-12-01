import pytest
from langchain_core.documents import Document

from rags._llm import get_db_path, load_documents, split_documents
from rags.fusion_rag import reciprocal_rank_fusion


def test_get_db_path_rejects_path_traversal():
    with pytest.raises(ValueError):
        get_db_path("../outside")


def test_load_documents_reads_supported_files_and_ignores_empty_files(tmp_path):
    (tmp_path / "guide.md").write_text("RAG guide", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("  ", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("not loaded", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].page_content == "RAG guide"
    assert documents[0].metadata["source"] == "guide.md"


def test_split_documents_preserves_source_metadata():
    source = Document(
        page_content="One two three four five six.",
        metadata={"source": "guide.md"},
    )

    chunks = split_documents([source], chunk_size=12, chunk_overlap=2)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "guide.md" for chunk in chunks)


def test_reciprocal_rank_fusion_deduplicates_and_prioritizes_consensus():
    shared = Document(page_content="shared passage", metadata={"source": "a.md"})
    first_only = Document(page_content="first result", metadata={"source": "b.md"})
    second_only = Document(page_content="second result", metadata={"source": "c.md"})

    fused = reciprocal_rank_fusion(
        [[shared, first_only], [second_only, shared]]
    )

    assert fused == [shared, second_only, first_only]
