"""Agentic RAG with a retrieval tool."""

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from rags._llm import get_llm, load_or_build_vectorstore, run_cli

VARIANT = "agentic_rag"


def run(query: str, rebuild: bool = False) -> str:
    vectorstore = load_or_build_vectorstore(VARIANT, rebuild)

    @tool
    def retrieve_tool(question: str) -> str:
        """Find relevant passages in the local document collection."""
        documents = vectorstore.similarity_search(question, k=4)
        return "\n\n".join(document.page_content for document in documents)

    agent = create_react_agent(get_llm(), [retrieve_tool])
    result = agent.invoke({"messages": [("user", query)]})
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    return "\n".join(
        str(part.get("text", part)) if isinstance(part, dict) else str(part)
        for part in content
    )


if __name__ == "__main__":
    run_cli(run)
