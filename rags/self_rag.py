"""Self-RAG with retrieval choice and answer reflection."""

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "self_rag"


class SelfRagState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str
    reflection: str


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    text = StrOutputParser()
    decide_chain = (
        ChatPromptTemplate.from_template(
            "Would external documents help answer this question? "
            "Reply only yes or no.\n{question}"
        )
        | llm
        | text
    )
    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer using the context. If it is empty or insufficient, "
            "state that clearly.\nContext: {context}\nQuestion: {question}"
        )
        | llm
        | text
    )
    reflect_chain = (
        ChatPromptTemplate.from_template(
            "Check whether the answer is supported by the context and answers "
            "the question. Reply with one short assessment.\n"
            "Context: {context}\nQuestion: {question}\nAnswer: {answer}"
        )
        | llm
        | text
    )

    def decide(state: SelfRagState) -> SelfRagState:
        result = decide_chain.invoke({"question": state["question"]})
        return {"documents": []} if not result.strip().lower().startswith("yes") else {}

    def retrieve(state: SelfRagState) -> SelfRagState:
        return {
            "documents": vectorstore.similarity_search(state["question"], k=4)
        }

    def generate(state: SelfRagState) -> SelfRagState:
        context = "\n\n".join(doc.page_content for doc in state["documents"])
        return {
            "answer": answer_chain.invoke(
                {"context": context, "question": state["question"]}
            )
        }

    def reflect(state: SelfRagState) -> SelfRagState:
        context = "\n\n".join(doc.page_content for doc in state["documents"])
        return {
            "reflection": reflect_chain.invoke(
                {
                    "context": context,
                    "question": state["question"],
                    "answer": state["answer"],
                }
            )
        }

    graph = StateGraph(SelfRagState)
    graph.add_node("decide", decide)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("reflect", reflect)
    graph.add_edge(START, "decide")
    graph.add_conditional_edges(
        "decide",
        lambda state: "retrieve" if state.get("documents") is None else "generate",
        {"retrieve": "retrieve", "generate": "generate"},
    )
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "reflect")
    graph.add_edge("reflect", END)
    return graph.compile().invoke({"question": query})["answer"]


if __name__ == "__main__":
    run_cli(run)
