"""RAG with LLM-based contextual compression of retrieved documents."""

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "rerank_rag"


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    retriever = ContextualCompressionRetriever(
        base_retriever=vectorstore.as_retriever(search_kwargs={"k": 8}),
        base_compressor=LLMChainExtractor.from_llm(llm),
    )
    documents = retriever.invoke(query)
    context = "\n\n".join(document.page_content for document in documents)
    prompt = ChatPromptTemplate.from_template(
        "Answer from the compressed context. If the context is insufficient, "
        "say so.\nContext: {context}\nQuestion: {question}"
    )
    return (prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": query}
    )


if __name__ == "__main__":
    run_cli(run)
