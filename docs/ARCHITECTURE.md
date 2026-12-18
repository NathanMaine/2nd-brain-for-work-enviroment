# Architecture

## Processes

```mermaid
flowchart LR
    subgraph CLIENTS["You"]
        direction TB
        CC["Claude Code (MCP)"]
        CHAT["Chat clients (OpenAI API)"]
        CLI["kb.py CLI"]
        DASH["Dashboard"]
    end

    subgraph DOCKER["Docker · 127.0.0.1 only"]
        direction TB
        API["Work Brain Trust API :8090<br/>search · chat · analysis<br/>ingestion · guardrails · scheduler"]
        QDRANT[("Qdrant :6333<br/>passage vectors + text")]
        GRAPH[("Knowledge graph<br/>Parquet files")]
    end

    subgraph AI["Your organization's AI service (HTTPS, API key)"]
        direction TB
        LLM["Chat model · LLM_URL<br/>answers, compare, judge, analysis"]
        EMB["Embedding model · EMBED_URL<br/>text to vectors"]
        RR["Rerank model · RERANK_URL<br/>relevance scoring (optional)"]
    end

    KF["Knowledge folder<br/>OneDrive / SharePoint sync<br/>mounted read-only"]

    CLIENTS --> API
    KF --> API
    API <--> QDRANT
    API <--> GRAPH
    API -->|"outbound, with AI_API_KEY"| AI
```

In the primary setup (`AI_BACKEND=remote`) all model compute happens on your organization's
servers and the API container calls it over HTTPS with `AI_API_KEY`; only the vector database,
graph and notes are on your computer. In local mode (`AI_BACKEND=local`) the same three roles
are llama.cpp servers on the Mac host (Qwen3.6-35B-A3B on :8080, Qwen3-Embedding-4B on :8081,
Qwen3-Reranker-0.6B on :8082), because containers on macOS cannot use the Metal GPU. The API
uses one worker process: the graph engine, the scheduler and folder sync are in-process
singletons. Upstream's `--workers 4` would have run four schedulers writing the same Parquet
files.

## Modules

| Module | Responsibility |
| --- | --- |
| `forge/config.py` | All settings ([CONFIGURATION.md](CONFIGURATION.md)) |
| `forge/api/main.py` | App startup (Qdrant collection with retry, graph load, bootstrap, scheduler), `/health`, token middleware, dashboard static files |
| `forge/api/routes/search.py` | `GET /api/search` |
| `forge/api/routes/proxy.py` | `/v1/chat/completions`, `/v1/models` (retrieval, rails, provenance) |
| `forge/api/routes/analysis.py` | compare, judge, contradiction scan, notes, folder sync and status |
| `forge/api/routes/ingest.py` | uploads, conversations, auto-capture, blog scraping and sources |
| `forge/api/routes/graph.py` | graph CRUD and algorithms |
| `forge/api/routes/dashboard.py` | dashboard summary and person pages |
| `forge/api/routes/events.py` | server-sent events and recent-event buffer |
| `forge/api/middleware/audit.py` | request audit log (`audit.jsonl`), credential query parameters masked |
| `forge/core/llm_client.py` | OpenAI-compatible chat against a hosted API or llama-server; API key header; `<think>` stripped; llama-only `chat_template_kwargs` only when enabled; JSON mode with retries; health ping on `AI_HEALTH_PATH` |
| `forge/core/embeddings.py` | `/v1/embeddings` with batching, API key header and TTL cache; query instruction (Qwen3 format) applied to queries only, and only when configured |
| `forge/core/reranker.py` | `/v1/rerank` with API key header; any failure falls back to fused order |
| `forge/core/retrieval.py` | `hybrid_search`: embed once → Qdrant top-N → BM25 fusion (0.7/0.3, min-max normalized) → rerank |
| `forge/core/qdrant_client.py` | REST client; `ensure_collection` (fails loudly on dimension mismatch); Universal Query API; delete by document |
| `forge/core/utils.py` | timestamps, slugs, and `ai_headers()` (the API key header for every model call) |
| `forge/ingest/folder_sync.py` | incremental folder ingestion keyed by content hash; entity mapping; deletions |
| `forge/ingest/notes.py` | notes: Markdown file, index, graph link, contradiction check |
| `forge/ingest/document_loader.py` | PDF, DOCX, PPTX, XLSX, TXT/MD, HTML, CSV text extraction |
| `forge/ingest/chunker.py` | fixed-size character chunking with overlap |
| `forge/ingest/upserter.py` | embed chunks and upsert with `document_id` and payload |
| `forge/ingest/pii_scrubber.py` | pattern-based PII redaction, off unless `PII_REDACTION=true` |
| `forge/ingest/conversation_miner.py` | chat export parsing (Claude, ChatGPT, Slack, JSONL, Markdown), entity and chunk classification |
| `forge/ingest/blog_scraper.py` | blog discovery, extraction and source list |
| `forge/graph/store.py` | Parquet persistence of nodes and edges |
| `forge/graph/engine.py` | networkx graph over active edges: traversal, PageRank, Louvain, shortest path, contradictions, authority, temporal queries |
| `forge/graph/models.py` | node, edge and result types |
| `forge/graph/analysis.py` | compare, judge, claim-level contradiction detection |
| `forge/graph/discovery.py` | pairwise relationship classification and shared-topic detection |
| `forge/graph/bootstrap.py` | first-start graph seeding |
| `forge/guardrails/rails.py` | local input and output rails |
| `forge/guardrails/actions.py` | rail actions: PII scrub, attribution extraction, provenance footer, audit logging |
| `forge/layers/engine.py` | layered context (identity, graph for the query and its keywords, retrieved chunks, full chunks) under a token budget |
| `forge/layers/ranker.py` | token estimates and per-layer budget allocation |
| `forge/layers/compressor.py` | text compression for layer 2, only when a search asks for it (`compress=true`) |
| `forge/mcp/transport.py` | `POST /mcp` JSON-RPC over Streamable HTTP |
| `forge/mcp/server.py` | `initialize`, `ping`, `tools/list`, `tools/call`; protocol version negotiation |
| `forge/mcp/tools.py` | the 23 MCP tools ([MCP_TOOLS.md](MCP_TOOLS.md)) |
| `forge/workers/scheduler.py` | APScheduler jobs: folder sync, discovery, optional scraping |
| `forge/workers/knowledge_worker.py` | scheduled folder sync |
| `forge/workers/discovery_worker.py` | scheduled relationship discovery (random pair sample) |
| `forge/workers/scrape_worker.py` | scheduled blog scraping |

Retained from upstream but not used by the running service (covered by tests):
`forge/core/sync.py` (combined vector and graph write helper), `forge/core/models.py`
(upstream data models), `forge/api/middleware/guardrails.py` (standalone guarded pipeline).

## How knowledge gets in

```mermaid
flowchart TB
    KF["Knowledge folder<br/>(scanned every 15 min)"] --> DIFF{"New or changed?<br/>size, date, then SHA-256"}
    NOTE["Note<br/>kb.py note · MCP add_knowledge"] --> CHUNK
    DIFF -- "unchanged" --> SKIP["Skip"]
    DIFF -- "deleted" --> DEL["Remove its passages<br/>expire its relationships"]
    DIFF -- "new or changed" --> LOAD["Extract text<br/>PDF · Word · PowerPoint · Excel<br/>Markdown · text · HTML · CSV"]
    LOAD --> CHUNK["Split into ~1,200-character passages<br/>prefixed with title and entity"]
    CHUNK --> EMB["Qwen3-Embedding<br/>passage vectors"]
    EMB --> QDRANT[("Qdrant<br/>replaces the document's old passages")]
    CHUNK --> GRAPH[("Knowledge graph<br/>entity --covers--> document")]
    QDRANT --> CHECK["Contradiction check<br/>compare with the most similar<br/>passages in other documents"]
    CHECK --> LLM["Qwen3.6<br/>do these claims conflict?"]
    LLM -- "conflict, confidence >= 0.6" --> GRAPH
    GRAPH -. "every 6 h" .-> DISC["Relationship discovery<br/>sample entity pairs, classify:<br/>agrees · disagrees · extends"]
    DISC -.-> GRAPH
```

Uploads (`POST /api/ingest/documents`), chat exports and auto-capture follow the same
extract, split and embed steps, but get no graph link, no contradiction check and no
update tracking. Blog scraping works the same way when enabled.

## How a question is answered

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant API as API :8090
    participant EMB as Embedding :8081
    participant Q as Qdrant
    participant RR as Reranker :8082
    participant G as Graph
    participant LLM as Qwen3.6 :8080

    You->>API: Question (chat, MCP or kb.py ask)
    API->>API: Input rails: block injection
    API->>EMB: Embed question (with query instruction)
    EMB-->>API: Question vector
    API->>Q: Nearest passages (candidates)
    Q-->>API: Passages + scores
    API->>API: Blend with keyword (BM25) scores
    API->>RR: Rerank candidates
    RR-->>API: Relevance scores, top 12 kept
    API->>G: Influential entities and known contradictions for the question keywords
    G-->>API: Graph context
    API->>LLM: Question + graph context + passages
    LLM-->>API: Draft answer
    API->>API: Output rails: flag unknown names, add [Sources]
    API-->>You: Answer with sources and provenance
```

## Data flow: a folder file

1. The scheduler runs `sync_folder` every `KNOWLEDGE_SYNC_MINUTES`.
2. A new or changed file (size/mtime changed, then SHA-256 changed) is loaded
   and chunked (1200 characters, 150 overlap). Each chunk is prefixed with `title (entity)`.
3. The file's old chunks are deleted by `document_id` and the new ones are embedded and upserted.
4. Graph: an entity node (type from the folder), a document node, and an `entity --covers--> document` edge.
5. The contradiction check compares the document's chunks with the nearest chunks from other
   documents (cosine ≥ 0.55, at most 12 LLM calls). Conflicts become `contradicts` edges between
   document nodes with both chunk ids as evidence and the claims in metadata.

## Data flow: a question through `/v1/chat/completions`

1. Input rails: prompt-injection block (and PII scrub, only with `PII_REDACTION=true`).
2. `hybrid_search` (top `CHAT_PASSAGES`, 12 by default, reranked) and layered context: identity, graph authority and
   contradictions for the question and its keywords, then the chunks.
3. Qwen3.6 generates the answer (thinking off).
4. Output rails: unknown cited names are annotated, the optional groundedness judge runs, and
   the `[Sources]` footer is added. The response also carries `neuralforge_provenance`
   with chunk ids and rerank scores.

## Persistence

| What | Where |
| --- | --- |
| Vectors + chunk payloads | Qdrant volume `neuralforge_qdrant-data` |
| Graph nodes/edges | `data/graph/{nodes,edges}.parquet` (volume `neuralforge_forge-data`) |
| Folder manifest | `data/knowledge_manifest.json` |
| Notes | `data/notes/<entity>/*.md` |
| Models | None stored in remote mode; `~/.neuralforge/models` on the host in local mode |
