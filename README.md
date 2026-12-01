# RAG-Techniques

Runnable examples of ten retrieval-augmented generation techniques built with
LangChain, LangGraph, Chroma, and Gemini.

## Setup

Use Python 3.10 or newer. From the repository root, install the packages and
create a local environment file:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. Gemini is used for generation and Google
embeddings are used when the key is available. To use the local Hugging Face
embedding fallback without a key, install its optional (large) dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-huggingface.txt
```

The Hugging Face model `sentence-transformers/all-MiniLM-L6-v2` is downloaded
on first use.

Put `.md`, `.rst`, or `.txt` source documents in `data\`. Empty files and other
file types are ignored.

## Run a technique

Run each example as a Python module from the repository root. The first run
must build its own index:

```powershell
python -m rags.simple_rag --query "What is retrieval augmented generation?" --rebuild
```

Later queries can omit `--rebuild`. Add `--rebuild` after changing source
documents. Each vector index is stored separately at
`..\db\<variant>_db`; `graph_rag` stores its graph there as `graph.json`.

| Module | Technique |
| --- | --- |
| `rags.simple_rag` | Recursive splitting and a LangChain retrieval runnable |
| `rags.corrective_rag` | Retrieval grading and query transformation graph |
| `rags.self_rag` | Retrieval decision and answer reflection graph |
| `rags.graph_rag` | LLM-extracted knowledge graph with NetworkX |
| `rags.sequential_rag` | Question decomposition and sequential retrieval graph |
| `rags.agentic_rag` | ReAct agent with a retrieval tool |
| `rags.hyde_rag` | Hypothetical-document retrieval |
| `rags.fusion_rag` | Multi-query retrieval with reciprocal-rank fusion |
| `rags.parent_document_rag` | Child-chunk search with persistent parent documents |
| `rags.rerank_rag` | Contextual compression with an LLM chain extractor |

Run focused tests with `python -m pytest`.
