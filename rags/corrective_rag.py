"""Corrective RAG with retrieval grading and query transformation."""

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "corrective_rag"


class CorrectiveState(TypedDict, total=False):
    question: str
    retrieval_query: str
    documents: list[Document]
    answer: str


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    text = StrOutputParser()
    grade_chain = (
        ChatPromptTemplate.from_template(
            "Does this document contain information that helps answer the "
            "question? Reply only yes or no.\nQuestion: {question}\n"
            "Document: {document}"
        )
        | llm
        | text
    )
    rewrite_chain = (
        ChatPromptTemplate.from_template(
            "Rewrite this question to improve document search. "
            "Return only the rewritten question.\n{question}"
        )
        | llm
        | text
    )
    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer the question using the context. If the context is "
            "insufficient, say so.\nContext: {context}\nQuestion: {question}"
        )
        | llm
        | text
    )

    def retrieve(state: CorrectiveState) -> CorrectiveState:
        docs = vectorstore.similarity_search(state["question"], k=5)
        return {"documents": docs, "retrieval_query": state["question"]}

    def grade(state: CorrectiveState) -> CorrectiveState:
        relevant = []
        for document in state["documents"]:
            decision = grade_chain.invoke(
                {
                    "question": state["question"],
                    "document": document.page_content,
                }
            )
            if decision.strip().lower().startswith("yes"):
                relevant.append(document)
        return {"documents": relevant}

    def transform(state: CorrectiveState) -> CorrectiveState:
        if state["documents"]:
            return {}
        rewritten = rewrite_chain.invoke({"question": state["question"]})
        return {
            "retrieval_query": rewritten,
            "documents": vectorstore.similarity_search(rewritten, k=5),
        }

    def generate(state: CorrectiveState) -> CorrectiveState:
        context = "\n\n".join(doc.page_content for doc in state["documents"])
        answer = answer_chain.invoke(
            {"context": context, "question": state["question"]}
        )
        return {"answer": answer}

    graph = StateGraph(CorrectiveState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("transform", transform)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "transform")
    graph.add_edge("transform", "generate")
    graph.add_edge("generate", END)
    return graph.compile().invoke({"question": query})["answer"]


if __name__ == "__main__":
    run_cli(run)
