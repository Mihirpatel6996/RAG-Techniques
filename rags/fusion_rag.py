"""Multi-query retrieval with reciprocal-rank fusion."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core._llm import get_llm, load_or_build_vectorstore, run_cli
from retrieval.hybrid_retrieval import reciprocal_rank_fusion

VARIANT = "fusion_rag"


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)
    llm = get_llm()
    query_chain = (
        ChatPromptTemplate.from_template(
            "Create three alternative search queries for this question. "
            "Return one query per line.\n{question}"
        )
        | llm
        | StrOutputParser()
    )
    alternatives = [
        line.strip().lstrip("0123456789.-) ").strip()
        for line in query_chain.invoke({"question": query}).splitlines()
        if line.strip()
    ]
    search_queries = [query, *alternatives[:3]]
    ranked_results = [
        vectorstore.similarity_search(search_query, k=5)
        for search_query in search_queries
    ]
    documents = reciprocal_rank_fusion(ranked_results)
    context = "\n\n".join(document.page_content for document in documents[:6])
    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer the question from the fused evidence. If it is insufficient, "
            "say so.\nEvidence:\n{context}\nQuestion: {question}"
        )
        | llm
        | StrOutputParser()
    )
    return answer_chain.invoke({"context": context, "question": query})


if __name__ == "__main__":
    run_cli(run)
