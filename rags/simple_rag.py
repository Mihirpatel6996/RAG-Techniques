"""Basic retrieval-augmented generation with a LangChain runnable."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "simple_rag"


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    documents = vectorstore.similarity_search(query, k=4)
    context = "\n\n".join(document.page_content for document in documents)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer only from the supplied context. If it does not contain "
                "the answer, say that you do not know.\n\nContext:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    chain = prompt | get_llm() | StrOutputParser()
    return chain.invoke({"context": context, "question": query})


if __name__ == "__main__":
    run_cli(run)
