"""Knowledge-graph RAG using LLMGraphTransformer and NetworkX."""

import json

import networkx as nx
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.graph_transformers import LLMGraphTransformer

from core._llm import (
    get_db_path,
    get_llm,
    load_documents,
    run_cli,
    split_documents,
)

VARIANT = "graph_rag"


def _build_graph() -> nx.MultiDiGraph:
    transformer = LLMGraphTransformer(llm=get_llm())
    graph = nx.MultiDiGraph()
    for document in transformer.convert_to_graph_documents(
        split_documents(load_documents())
    ):
        for node in document.nodes:
            graph.add_node(node.id, **node.properties)
        for relationship in document.relationships:
            graph.add_edge(
                relationship.source.id,
                relationship.target.id,
                type=relationship.type,
                **relationship.properties,
            )
    return graph


def _save_graph(graph: nx.MultiDiGraph, path) -> None:
    payload = {
        "nodes": [
            {"id": node, **properties}
            for node, properties in graph.nodes(data=True)
        ],
        "edges": [
            {"source": source, "target": target, **properties}
            for source, target, properties in graph.edges(data=True)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_graph(path) -> nx.MultiDiGraph:
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.MultiDiGraph()
    for node in payload["nodes"]:
        graph.add_node(node["id"], **{key: value for key, value in node.items() if key != "id"})
    for edge in payload["edges"]:
        graph.add_edge(
            edge["source"],
            edge["target"],
            **{
                key: value
                for key, value in edge.items()
                if key not in {"source", "target"}
            },
        )
    return graph


def run(query: str, rebuild: bool = False) -> str:
    db_path = get_db_path(VARIANT)
    db_path.mkdir(parents=True, exist_ok=True)
    graph_path = db_path / "graph.json"
    if rebuild:
        graph = _build_graph()
        _save_graph(graph, graph_path)
    elif graph_path.is_file():
        graph = _load_graph(graph_path)
    else:
        raise FileNotFoundError(
            f"No graph exists for '{VARIANT}'. Run with --rebuild first."
        )

    query_terms = {term.casefold() for term in query.split() if len(term) > 2}
    matching_edges = []
    for source, target, properties in graph.edges(data=True):
        edge_text = " ".join(
            [str(source), str(target), *(str(value) for value in properties.values())]
        ).casefold()
        if any(term in edge_text for term in query_terms):
            matching_edges.append(f"{source} -[{properties.get('type', 'related_to')}]-> {target}")
    context = "\n".join(matching_edges[:20])
    prompt = ChatPromptTemplate.from_template(
        "Answer the question using the graph facts. If none are relevant, "
        "say that the graph does not contain enough information.\n"
        "Graph facts:\n{context}\nQuestion: {question}"
    )
    return (prompt | get_llm() | StrOutputParser()).invoke(
        {"context": context, "question": query}
    )


if __name__ == "__main__":
    run_cli(run)
