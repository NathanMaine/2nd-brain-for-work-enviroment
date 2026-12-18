# Design spec

**Base:** forked from `NathanMaine/neuralforge@340b4df` (upstream is Apache 2.0; this project is MIT)
**Primary target:** a computer running Docker (developed on an Apple Silicon Mac with Docker
Desktop) connected to **an organization's own AI service**: model compute stays on that
service, the index stays local.
**Optional target:** Apple Silicon Mac, 48 GB unified memory, running open models locally.
**Purpose:** a knowledge base that accumulates project knowledge, SME notes, decisions and
updates, and makes them available to AI tools via HTTP, an OpenAI-compatible endpoint, and MCP.
The vector database, graph and notes are stored locally. In the primary mode document text,
questions and retrieved passages are sent to the configured AI service
([SECURITY.md](SECURITY.md#what-is-sent-to-the-ai-service)); in local mode nothing leaves the computer.

## 1. Models

Three roles, each reached over HTTP at a configurable base URL. `AI_BACKEND` chooses the mode
([CONFIGURATION.md](CONFIGURATION.md#ai-backend-and-credentials)); everything else is shared.

### Primary: the organization's API (`AI_BACKEND=remote`)

| Role | Request | Needs | Setting |
|---|---|---|---|
| Chat | `POST {LLM_URL}/v1/chat/completions` (streaming; `response_format: json_object` for analysis) | A chat model the service exposes; JSON-mode support | `LLM_URL`, `LLM_MODEL` |
| Embeddings | `POST {EMBED_URL}/v1/embeddings` (batched, 16 texts per request) | An embedding model; the vector size must be set as `EMBED_DIM` | `EMBED_URL`, `EMBED_MODEL`, `EMBED_DIM` |
| Reranking (optional) | `POST {RERANK_URL}/v1/rerank` returning `results[].index` and `relevance_score` | A rerank model, or `RERANK_ENABLED=false` | `RERANK_URL`, `RERANK_MODEL` |

One key (`AI_API_KEY`) authenticates all three, as `Authorization: Bearer <key>` or the raw
key in `AI_AUTH_HEADER`. The Qwen-specific pieces are off: no `chat_template_kwargs`, no
embedding query instruction, health probe on `/v1/models`. Design decisions and limits:

- **OpenAI-compatible only.** The request paths are fixed. Services with other paths (native
  Azure OpenAI deployment URLs, Bedrock, Vertex) need an OpenAI-compatible gateway in front.
- **One shared key**, sent as a static header. No OAuth, SSO or token refresh flows.
- **No model compute locally**, so no GPU or memory requirement, but every indexing and question
  step is a metered network call ([OPERATIONS.md](OPERATIONS.md#api-usage-and-cost)).
- **Embedding dimension is part of the index.** A different embedding model needs a new Qdrant
  collection and a full re-index.

### Local mode (optional, `AI_BACKEND=local`, the code default)

| Role | Model | File (GGUF) | Size | Server |
|---|---|---|---|---|
| LLM | Qwen3.6-35B-A3B (MoE, ~3B active) | `unsloth/Qwen3.6-35B-A3B-GGUF` / `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | 22.1 GB | llama-server :8080 |
| Embedding | Qwen3-Embedding-4B | `Qwen/Qwen3-Embedding-4B-GGUF` / `Qwen3-Embedding-4B-Q8_0.gguf` | 4.3 GB | llama-server :8081 (`--embedding --pooling last`) |
| Reranker | Qwen3-Reranker-0.6B | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` / `qwen3-reranker-0.6b-q8_0.gguf` | 0.64 GB | llama-server :8082 (`--rerank`) |

File names and sizes were verified against the Hugging Face API on 2026-09-23.
The embedding model can be swapped for `Qwen3-Embedding-0.6B` (1024-dim, 0.64 GB) via
`EMBED_PROFILE=lite` if memory is tight ([CONFIGURATION.md](CONFIGURATION.md#common-changes)). Changing embedding models requires a new Qdrant collection.

### Memory budget (48 GB)

| Item | Estimate |
|---|---|
| Qwen3.6-35B-A3B Q4_K_M weights | 22.1 GB |
| LLM KV cache (32K ctx, 2 slots) | ~2-4 GB (estimate; Qwen3.6 hybrid attention keeps KV small) |
| Qwen3-Embedding-4B Q8_0 | 4.3 GB + ~0.5 GB |
| Qwen3-Reranker-0.6B Q8_0 | 0.64 GB + ~0.3 GB |
| **GPU-resident total** | **~30-32 GB** (macOS default GPU wired limit is ~75% of RAM = ~36 GB) |
| Docker VM (API + Qdrant) | 2-4 GB |
| macOS + other apps | 8-12 GB |

## 2. Architecture

Primary mode: the API container calls the organization's AI service over HTTPS; Qdrant, the
graph and notes are local ([ARCHITECTURE.md](ARCHITECTURE.md)). Local mode, below: the same
three roles are llama-servers on the Mac host.

```
 macOS host (Metal GPU)                      Docker Desktop (Linux VM, CPU only)
 ┌───────────────────────────────┐          ┌──────────────────────────────────────┐
 │ llama-server :8080  Qwen3.6   │◀─────────│ neuralforge-api :8090 (127.0.0.1)    │
 │ llama-server :8081  Embedding │◀─────────│  FastAPI · networkx graph · rails    │
 │ llama-server :8082  Reranker  │◀─────────│  folder sync · discovery · MCP /mcp  │
 └───────────────────────────────┘ host.    │                                      │
                                   docker.  │ qdrant :6333 (127.0.0.1)             │
 ~/Knowledge  (OneDrive-synced) ──internal──▶ mounted read-only at /data/knowledge  │
                                            └──────────────────────────────────────┘
```

Models run natively because Docker containers on macOS cannot reach the Metal GPU.
All published ports bind to `127.0.0.1` only.

## 3. Capabilities and how each works on this build

| Capability | Implementation | Status vs upstream |
|---|---|---|
| Hybrid search | query embedding (instructed) → Qdrant cosine top-N → BM25 fusion → Qwen3 reranker → top-k | **Rebuilt**: upstream never called the reranker and ran 3-4 separate searches per request |
| Layered context (L0-L3) | unchanged engine, fed by the single hybrid search | Fixed wiring |
| OpenAI-compatible RAG proxy `/v1/chat/completions` | llama.cpp backend, context injection, rails, provenance with chunk citations | Backend swapped |
| **Compare** | `POST /api/compare` + MCP `compare_experts`: evidence from both sides on a topic, LLM verdict (agrees / disagrees / extends / unrelated), agreement and disagreement points, citations, optional persist as edge | **New** (upstream only had this inside the background worker) |
| **Judge** | `POST /api/judge` + MCP `judge_claim`: verifies a claim or answer against retrieved evidence → supported / contradicted / insufficient, with cited chunk ids | **New** |
| Relationship discovery | scheduled worker compares entity pairs on shared topics, persists edges with evidence | **Fixed**: upstream never persisted edges (result discarded) and mapped `agrees`→`related_to` due to enum mismatch |
| Contradiction detection | (a) graph: `contradicts` edges, paired with `agrees_with` only on the same node pair; (b) **claim-level**: newly ingested or changed documents are checked against nearest chunks from other documents, and conflicts are stored as `contradicts` edges between document nodes with both excerpts as evidence | **Extended**: upstream only saw pre-existing edges and paired any agree edge touching either node (noisy) |
| Expert communities | Louvain (networkx) | cuGraph not used on Mac (code path left in place, inactive); networkx is fast enough under ~10K nodes |
| Influence ranking | PageRank × topic-matched edges (node names and edge `topic` metadata) | Topic match extended to edge metadata |
| Temporal knowledge | `valid_from`/`valid_to`, `supersedes`, timeline, as-of queries | Unchanged |
| Shortest path / traversal | networkx | Unchanged |
| Guardrails | Native local rails: PII scrub, prompt-injection heuristics, attribution check, optional groundedness judge, provenance | **Replaced**: upstream NeMo config pointed at a NIM engine and referenced undefined actions; it silently disabled itself when NeMo was absent |
| Knowledge folder sync | Walks the mounted OneDrive folder, incremental by content hash, re-ingests changed files, deletes removed files, maps folders to entities | **New** |
| Notes (accumulate knowledge) | `POST /api/ingest/note` + MCP `add_knowledge`: saved as Markdown in the data volume, indexed, graph-linked, contradiction-checked | **New** |
| Document formats | PDF, DOCX, PPTX, XLSX, TXT, MD, HTML, CSV | PPTX and XLSX **new** |
| MCP | Streamable HTTP JSON-RPC at `/mcp`: 22 tools including compare, judge, scan_contradictions, add_knowledge, sync_knowledge ([MCP_TOOLS.md](MCP_TOOLS.md)) | Extended |
| Health | reports each dependency (Qdrant, LLM, embed, rerank); `status` = `degraded` if any is down | **Fixed**: upstream always reported `healthy` |
| Qdrant init | collection auto-created at startup (with retry while Qdrant boots) with correct dimension; mismatch fails loudly | **Fixed** (upstream required manual init) |
| Qdrant search | Universal Query API `/points/query` | **Fixed**: upstream used `/points/search`, which is absent from the Qdrant 1.19.1 OpenAPI spec, with `qdrant:latest` |

### Other upstream defects fixed on this branch

| Defect | Fix |
| --- | --- |
| Discovery always checked the same first 20 entity pairs in sorted order | random sample each run |
| Graph context for chat answers matched the whole question against node names, so it was almost always empty | matches the question and each of its keywords |
| Expired relationships still counted in PageRank, communities and rankings | analysis uses active edges only; history remains queryable |
| MCP endpoint answered notifications with a body and advertised only protocol 2024-11-05 | `202` for notifications, `ping`, version negotiation (2025-06-18, 2025-03-26, 2024-11-05) |
| Conversations, auto-capture and blog scraping used a different chunk size from uploads | one `CHUNK_SIZE` for every path |
| Dockerfile ran `uvicorn --workers 4`: four schedulers and four graph engines overwriting the same Parquet files | one worker |
| Graph bootstrap seeded 20 generic AI/tech concepts ("blockchain", "quantum computing") that distort communities and rankings | opt-in via `BOOTSTRAP_CONCEPTS` |
| `networkx` (the only graph backend off-GPU) missing from requirements; versions unpinned | added; all pins exact |
| Examples called `/api/v1/*` routes, including YouTube/arXiv ingestion that was never implemented | replaced by `examples/kb.py` against real routes |
| Search, compare and judge reported "nothing found" when the embedding server was down | outage reported as an error, distinct from an empty result |
| DOCX text joined into a single paragraph | paragraph, heading and table aware |
| Unused settings (`HOST`, `PORT`, `GRAPH_RELOAD_INTERVAL`) | removed |

## 4. Knowledge folder convention

Mount one folder (default `~/Knowledge`, typically synced from OneDrive or SharePoint) read-only.
The first two path levels decide the entity a document belongs to:

```text
Knowledge/
  projects/<name>/...    → entity <name>, node type project
  people/<name>...       → entity <name>, node type expert (SME)
  teams/<name>/...       → team
  systems/<name>/...     → system
  customers/<name>/...   → customer
  products/<name>/...    → product
  decisions/...          → entity "decisions", node type decision
  <anything-else>/...    → entity <anything-else>, node type concept
  file-at-root.md        → entity "general"
```

Files named in `people/` may be single files (`people/sample-person.md` → entity `sample-person`).
OneDrive "online-only" placeholders cannot be read; set the folder to "Always keep on this device."

## 5. Configuration

Every setting, with defaults: [CONFIGURATION.md](CONFIGURATION.md).

## 6. Files

| Path | Purpose |
| --- | --- |
| `scripts/models.sh` | local mode only: download, start, stop, restart, status and logs for the three llama-servers |
| `scripts/smoke_test.py` | live end-to-end check of your model endpoints and the API ([TESTING.md](TESTING.md)) |
| `check_env.sh` | preflight. Remote mode: Docker, ports, knowledge folder, each AI URL answers with your key. Local mode: also hardware, llama.cpp, model files |
| `docker-compose.yml` | `neuralforge` + `qdrant`, localhost-only, knowledge folder read-only |
| `Dockerfile` | API image: `python:3.12-slim`, unprivileged user, one worker |
| `examples/kb.py` | command-line client |
| `forge/` | application code ([ARCHITECTURE.md](ARCHITECTURE.md#modules)) |
| `web/` | dashboard |
| `tests/` | test suite ([TESTING.md](TESTING.md)) |

## 7. Verification

1. Test suite: passes with all model servers and Qdrant simulated (`python -m pytest`),
   including end-to-end folder sync → hybrid search → compare / judge / contradiction tests
   on an in-memory Qdrant and a deterministic fake embedder.
2. The API boots natively on macOS (no Docker, no models) and reports each missing
   dependency via `/health` → `degraded`.
3. Against your real AI service (or, in local mode, once models are downloaded):
   `scripts/smoke_test.py --write` must pass before relying on the system.
4. Remote mode was exercised only against a mock OpenAI-style server that enforces a Bearer key
   (clients, `check_env.sh`, smoke test). It has not been run against a real organization's API.

### Items only a live run can verify (not verifiable without the real service or models)

Remote mode:

- That the service really is OpenAI-compatible at these paths, accepts `response_format: json_object`
  and streaming, and does not reject any request field
- The embedding model's vector size equals `EMBED_DIM` (`check_env.sh` and the smoke test check this;
  vectors need not be unit length: Qdrant's docs say vectors are "automatically normalized during upload" for Cosine, <https://qdrant.tech/documentation/manage-data/collections/>)
- That `AI_HEALTH_PATH` (default `/v1/models`) is served and returns 200 with the key
- Rate limits, quotas and cost of a first full index
- What the service logs and retains ([SECURITY.md](SECURITY.md#what-is-sent-to-the-ai-service))

Local mode:

- Qwen3-Embedding-4B GGUF output via llama-server: dim 2560 and whether an EOS token must be appended
  (the smoke test checks query/document similarity ordering)
- Qwen3-Reranker GGUF scores through `/v1/rerank` rank relevant above irrelevant
- Qwen3.6 honors `chat_template_kwargs.enable_thinking=false` and returns parseable JSON
- Tokens/sec and total memory on the target Mac
- That containers reach `127.0.0.1`-bound llama-servers via `host.docker.internal`
  (expected on Docker Desktop for Mac; not on Colima)

## 8. Out of scope

- Microsoft Graph API connector (needs Entra app registration and admin consent; OneDrive sync is used instead)
- Non-OpenAI-compatible AI APIs, separate keys per service, OAuth/SSO token flows, request signing
- Multi-user access, SharePoint permission trimming (single-user, localhost-only by design)
- Audio/video transcription (upstream listed media types but had no transcriber)
- NIM, Triton, TensorRT-LLM, NeMo Guardrails (NVIDIA-only; removed). cuGraph's code path
  remains but never activates on macOS.
