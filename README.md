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

The reusable pipeline modules also support PDF, image, CSV/XLS/XLSX, and DOCX
input through `ingestion.multi_format_ingestion`. Image ingestion uses
Tesseract OCR and Gemini Vision; install the Tesseract executable separately
and configure `GOOGLE_API_KEY`. The existing RAG command-line examples continue
to index only `.md`, `.rst`, and `.txt` files.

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

## Overall architecture

The runnable techniques share model, document, embedding, vector-store, and
CLI helpers from `core._llm`, while each applies its own retrieval or reasoning
strategy. The separate reusable pipeline exposes the configurable ingestion,
chunking, storage, and retrieval options shown below.

```mermaid
flowchart TB
    subgraph Pipeline["REUSABLE PIPELINE - compose the stages"]
        direction LR
        Sources["INPUT FILES<br/>.md .rst .txt | PDF | DOCX<br/>CSV XLS XLSM XLSX<br/>BMP GIF JPEG JPG PNG TIF TIFF"]
        Ingestion["INGESTION<br/>text | PDF | DOCX<br/>spreadsheets | image OCR / vision"]
        Chunking["CHUNKING<br/>headings | paragraphs<br/>tables | bullets | semantic"]
        Storage["STORAGE<br/>Chroma | FAISS<br/>Qdrant | hybrid"]
        Retrieval["RETRIEVAL<br/>vector | BM25 | hybrid<br/>RRF | compression | ensemble"]

        Sources --> Ingestion --> Chunking --> Storage --> Retrieval
    end

    subgraph Examples["RUNNABLE RAG EXAMPLES"]
        direction LR
        Query([QUESTION])
        Core["SHARED CORE - core._llm<br/>LLM | embeddings | document / vector helpers"]
        Techniques["TECHNIQUES<br/>Simple | Corrective | Self | Graph | Sequential<br/>Agentic | HyDE | Fusion | Parent-Document | Rerank"]
        Answer([ANSWER])

        Query --> Techniques --> Answer
        Core -. shared helpers .-> Techniques
    end

    classDef source fill:#EAF2FF,stroke:#2563EB,color:#172554,stroke-width:2px
    classDef stage fill:#E8F7F1,stroke:#059669,color:#064E3B,stroke-width:2px
    classDef core fill:#F3E8FF,stroke:#7C3AED,color:#3B0764,stroke-width:2px
    classDef techniques fill:#FFF7E6,stroke:#D97706,color:#78350F,stroke-width:2px
    classDef endpoint fill:#ECFDF5,stroke:#16A34A,color:#14532D,stroke-width:2px

    class Sources source
    class Ingestion,Chunking,Storage,Retrieval stage
    class Core core
    class Techniques techniques
    class Query,Answer endpoint
```

## Technique flows

GitHub renders these Mermaid diagrams directly in the README.

### Simple RAG

```mermaid
flowchart LR
    Q([Question]) --> S[Similarity search<br/>top 4 chunks]
    S --> C[Assemble context]
    C --> L[Answer with the LLM]
    L --> A([Answer])
```

### Corrective RAG

```mermaid
flowchart LR
    Q([Question]) --> R[Retrieve top 5 chunks]
    R --> G[Grade chunks for relevance]
    G --> D{Any relevant chunks?}
    D -- Yes --> A[Generate from retrieved context]
    D -- No --> W[Rewrite the search query]
    W --> R2[Retrieve again]
    R2 --> A
    A --> O([Answer])
```

### Self-RAG

```mermaid
flowchart LR
    Q([Question]) --> D{Would documents help?}
    D -- Yes --> R[Retrieve top 4 chunks]
    D -- No --> E[Use empty context]
    R --> G[Generate answer]
    E --> G
    G --> F[Reflect on answer support]
    F --> A([Answer])
```

### Graph RAG

```mermaid
flowchart LR
    subgraph Build["Index build (on --rebuild)"]
        Docs[Source documents] --> Extract[Extract entities and relationships]
        Extract --> Graph[(Knowledge graph)]
    end
    subgraph Query["Query time"]
        Q([Question]) --> Match[Match query terms to graph edges]
        Graph --> Match
        Match --> Facts[Relevant graph facts]
        Facts --> L[Answer with the LLM]
        Q --> L
        L --> A([Answer])
    end
```

### Sequential RAG

```mermaid
flowchart LR
    Q([Question]) --> D[Decompose into up to 4 sub-questions]
    D --> R[Retrieve for each, in order]
    R --> C[Accumulate evidence]
    C --> S[Synthesize answer to original question]
    S --> A([Answer])
```

### Agentic RAG

```mermaid
flowchart LR
    Q([Question]) --> Agent[ReAct agent]
    Agent --> Decide{Call retrieval tool?}
    Decide -- Yes --> Search[Search local documents]
    Search --> Results[Return relevant passages]
    Results --> Agent
    Decide -- No --> A([Final answer])
```

### HyDE

```mermaid
flowchart LR
    Q([Question]) --> H[Generate hypothetical answer passage]
    H --> S[Search using the passage]
    S --> D[Retrieve matching source chunks]
    D --> L[Answer original question with context]
    Q --> L
    L --> A([Answer])
```

### Fusion RAG

```mermaid
flowchart LR
    Q([Question]) --> M[Create original + up to 3 query variants]
    M --> S[Search for each query]
    S --> F[Reciprocal-rank fusion<br/>deduplicate and combine]
    F --> C[Use top 6 chunks as context]
    C --> L[Generate answer]
    L --> A([Answer])
```

### Parent-Document RAG

```mermaid
flowchart LR
    Docs[Source documents] --> P[Split into parent chunks]
    P --> C[Split parents into child chunks]
    C --> Index[(Index child chunks)]
    P --> Store[(Persistent parent store)]
    Q([Question]) --> S[Search child-chunk index]
    Index --> S
    S --> Fetch[Fetch matching parent documents]
    Store --> Fetch
    Fetch --> L[Answer with parent context]
    Q --> L
    L --> A([Answer])
```

### Rerank RAG (contextual compression)

```mermaid
flowchart LR
    Q([Question]) --> S[Retrieve up to 8 chunks]
    S --> C[LLM extracts relevant context]
    C --> L[Generate answer from compressed context]
    Q --> L
    L --> A([Answer])
```

Run focused tests with `python -m pytest`.

## Reusable pipeline

The `core` package provides shared Gemini, embeddings, Chroma, and document
helpers. Use the ingestion router to load files, then select a chunker and
store:

```python
from chunking import chunk_by_headings
from ingestion import ingest_directory
from storing import store_in_chroma

documents = ingest_directory("data")
chunks = chunk_by_headings(documents)
store_in_chroma(chunks, collection_name="project_docs")
```

Other chunkers are available for paragraphs, tables, bullet points, and
embedding-based semantic boundaries. The `storing` package includes Chroma,
local FAISS, local Qdrant, and dense-plus-BM25 storage. The `retrieval` package
provides vector, BM25, reciprocal-rank hybrid, contextual compression, and
weighted ensemble retrieval helpers. FAISS and Qdrant data can be reopened
with `load_faiss_store` and `load_qdrant_store`.
