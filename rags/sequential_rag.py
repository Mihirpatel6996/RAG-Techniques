"""Sequential RAG that decomposes and retrieves each sub-question in order."""

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from core._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "sequential_rag"


class SequentialState(TypedDict, total=False):
    question: str
    subquestions: list[str]
    documents: list[Document]
    answer: str


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    text = StrOutputParser()
    decompose_chain = (
        ChatPromptTemplate.from_template(
            "Break this question into at most four short, ordered search "
            "questions. Return one question per line.\n{question}"
        )
        | llm
        | text
    )
    synthesize_chain = (
        ChatPromptTemplate.from_template(
            "Answer the original question using the evidence gathered in "
            "sequence. Explain if evidence is missing.\n"
            "Original question: {question}\nEvidence:\n{context}"
        )
        | llm
        | text
    )

    def decompose(state: SequentialState) -> SequentialState:
        lines = decompose_chain.invoke({"question": state["question"]}).splitlines()
        questions = [
            line.strip().lstrip("0123456789.-) ").strip()
            for line in lines
            if line.strip()
        ]
        return {"subquestions": questions or [state["question"]], "documents": []}

    def retrieve_sequentially(state: SequentialState) -> SequentialState:
        documents: list[Document] = []
        for subquestion in state["subquestions"]:
            documents.extend(vectorstore.similarity_search(subquestion, k=3))
        return {"documents": documents}

    def synthesize(state: SequentialState) -> SequentialState:
        context = "\n\n".join(doc.page_content for doc in state["documents"])
        return {
            "answer": synthesize_chain.invoke(
                {"question": state["question"], "context": context}
            )
        }

    graph = StateGraph(SequentialState)
    graph.add_node("decompose", decompose)
    graph.add_node("retrieve", retrieve_sequentially)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile().invoke({"question": query})["answer"]


if __name__ == "__main__":
    run_cli(run)
