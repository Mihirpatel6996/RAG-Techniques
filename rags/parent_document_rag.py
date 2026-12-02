"""Parent-document retrieval with a persistent parent document store."""

from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import LocalFileStore
from langchain.storage._lc_store import create_kv_docstore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core._llm import (
    get_db_path,
    get_llm,
    get_vectorstore,
    load_documents,
    reset_variant_db,
    run_cli,
)

VARIANT = "parent_document_rag"


def run(query: str, rebuild: bool = False) -> str:
    db_path = get_db_path(VARIANT)
    if rebuild:
        reset_variant_db(VARIANT)
    elif not (db_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"No index exists for '{VARIANT}'. Run with --rebuild first."
        )

    vectorstore = get_vectorstore(VARIANT)
    parent_store = LocalFileStore(str(db_path / "parents"))
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=create_kv_docstore(parent_store),
        child_splitter=RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50,
        ),
        parent_splitter=RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200,
        ),
        search_kwargs={"k": 4},
    )
    if rebuild:
        retriever.add_documents(load_documents())

    documents = retriever.invoke(query)
    context = "\n\n".join(document.page_content for document in documents)
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_template(
        "Answer using the retrieved parent documents. If they do not contain "
        "the answer, say so.\nContext: {context}\nQuestion: {question}"
    )
    return (prompt | get_llm() | StrOutputParser()).invoke(
        {"context": context, "question": query}
    )


if __name__ == "__main__":
    run_cli(run)
