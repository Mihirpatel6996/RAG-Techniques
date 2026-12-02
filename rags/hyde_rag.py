"""Hypothetical-document embeddings for improved retrieval."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "hyde_rag"


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    text = StrOutputParser()
    hypothetical_chain = (
        ChatPromptTemplate.from_template(
            "Write a short hypothetical passage that could answer this "
            "question. Do not mention that it is hypothetical.\n{question}"
        )
        | llm
        | text
    )
    hypothetical_document = hypothetical_chain.invoke({"question": query})
    documents = vectorstore.similarity_search(hypothetical_document, k=4)
    context = "\n\n".join(document.page_content for document in documents)
    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer the question using only the retrieved context. "
            "If it is insufficient, say so.\nContext: {context}\n"
            "Question: {question}"
        )
        | llm
        | text
    )
    return answer_chain.invoke({"context": context, "question": query})


if __name__ == "__main__":
    run_cli(run)
