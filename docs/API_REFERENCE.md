# API reference

Base URL: `http://127.0.0.1:8090`. JSON in and out unless noted. Interactive schema:
`http://127.0.0.1:8090/docs` (Swagger UI) and `/openapi.json`.

**Authentication.** None by default (the API listens on `127.0.0.1` only). When
`FORGE_API_TOKEN` is set, every `/api/*`, `/v1/*` and `/mcp` request needs
`Authorization: Bearer <token>`; `GET /api/events` also accepts `?token=<token>`. `/health`,
`/docs`, `/openapi.json` and the dashboard page (`/`, `/static/*`) stay open. Missing or
wrong token: `401 {"error": "unauthorized"}`.

**Errors.** Validation errors return `422` with FastAPI's `detail` list. Service errors are
noted per endpoint.

## Contents

| Area | Endpoints |
| --- | --- |
| [Service](#service) | `GET /`, `GET /health` |
| [Search and chat](#search-and-chat) | `GET /api/search`, `POST /v1/chat/completions`, `GET /v1/models` |
| [Analysis](#analysis) | `POST /api/compare`, `POST /api/judge`, `POST /api/review`, `POST /api/contradictions/scan` |
| [Ingestion](#ingestion) | `POST /api/ingest/note`, `POST /api/ingest/folder/sync`, `GET /api/ingest/folder/status`, `POST /api/ingest/documents`, `POST /api/ingest/conversations`, `POST /api/ingest/auto-capture`, `GET /api/ingest/auto-capture/status`, `POST /api/ingest/blog`, `GET /api/ingest/sources`, `POST /api/ingest/sources` |
| [Graph](#graph) | `/api/graph/nodes`, `/api/graph/edges`, `traverse`, `contradictions`, `experts-for`, `rankings`, `pagerank`, `communities`, `shortest-path`, `timeline`, `stats` |
| [Dashboard and events](#dashboard-and-events) | `GET /api/dashboard`, `GET /api/experts`, `GET /api/expert/{slug}`, `GET /api/events`, `GET /api/events/recent` |
| [MCP](#mcp) | `POST /mcp` |

---

## Service

### `GET /`

The web dashboard (HTML). Static assets are served from `/static/`.

### `GET /health`

Checks every dependency on each call.

```json
{
  "status": "healthy",
  "problems": [],
  "version": "1.1.0-apple-silicon",
  "services": {
    "qdrant": "green",
    "collection": "exists",
    "models": {"llm": true, "embedding": true, "reranker": true},
    "graph": {"nodes": 42, "edges": 97},
    "guardrails": {"enabled": true, "judge": false},
    "scheduler": {"running": true}
  }
}
```

| Field | Values |
| --- | --- |
| `status` | `healthy` or `degraded` |
| `problems` | any of `qdrant`, `qdrant_collection_dimension`, `llm`, `embedding`, `reranker` |
| `services.qdrant` | `green`, `yellow` (collection not fully optimized), `red` (unreachable or missing) |
| `services.collection` | startup result: `created`, `exists`, `unavailable`, `dimension_mismatch` |
| `services.models.reranker` | `null` when `RERANK_ENABLED=false` |

---

## Search and chat

### `GET /api/search`

Hybrid search plus layered context for an LLM.

| Query parameter | Default | Description |
| --- | --- | --- |
| `q` | required | Search text |
| `limit` | `10` | Results, 1-100 |
| `expert` | none | Restrict to one entity |
| `max_tokens` | `4000` | Context budget, 100-32000 |
| `layers` | `3` | Context layers to fill, 0-3 |
| `compress` | `false` | Shorten layer-2 chunks. This rewrites the text: filler words are removed and layout is collapsed |

Response:

```json
{
  "query": "alpha cutover",
  "keywords": ["alpha", "cutover"],
  "results": [
    {
      "score": 0.71, "combined_score": 0.93, "bm25_score": 2.4, "rerank_score": 0.98,
      "expert": "alpha", "title": "plan", "text": "plan (alpha)\nAtlas cutover...",
      "source": "projects/alpha/plan.md", "chunk_index": 0, "id": "<point id>",
      "document_id": "<id>", "source_type": "knowledge", "entity_type": "project",
      "modified_at": "2026-09-20T14:02:11+00:00", "ingested_at": "2026-09-23T10:00:00"
    }
  ],
  "context": {
    "layer_0": "identity", "layer_1": "graph context", "layer_2": "retrieved chunks",
    "layer_3": "full chunks", "total_tokens": 2310, "layers_used": [0, 1, 2, 3],
    "experts_referenced": ["alpha"], "assembled": "<all layers as one string>"
  }
}
```

`score` is vector similarity; `combined_score` blends normalized vector and keyword scores
(0.7/0.3); `rerank_score` is present when the reranker ran. If the embedding server is down,
`results` is empty and `"error": "embedding server unavailable"` is added.

### `POST /v1/chat/completions`

OpenAI-compatible chat with automatic retrieval.

| Body field | Default | Description |
| --- | --- | --- |
| `messages` | required | OpenAI message list |
| `stream` | `false` | Server-sent events stream |
| `max_tokens` | `1000` | Answer length limit |
| `temperature` | `0.7` | Sampling temperature |

| Header | Effect |
| --- | --- |
| `X-NeuralForge-Bypass: true` | Skip retrieval and rails; send messages to the model as-is |
| `X-NeuralForge-Review: true` | Answer in review mode (draft, three searches, compare, challenge, revise); the reply shows its steps below the answer. Up to `REVIEW_MAX_CALLS` model calls. `Bypass` wins if both are sent. See [REVIEW_MODE.md](REVIEW_MODE.md) |

| Status | Meaning |
| --- | --- |
| 400 | Invalid JSON, or `messages` is not a list of objects with string or part-list content |
| 403 | Blocked by an input or output rail, or a `Host`/`Origin` that is not allowed |
| 502 | The chat model could not be reached or returned an error (also for streaming requests) |
| 503 | Document search is unavailable (`retrieval_unavailable`); no answer was generated |

A stream that fails after it has started ends with an `error` event and no `[DONE]`.

Non-streaming responses are standard OpenAI chat completions plus:

```json
"neuralforge_provenance": {
  "experts_referenced": ["alpha"],
  "context_injected": true,
  "guardrails_applied": true,
  "sources": [{"expert": "alpha", "title": "plan", "source": "projects/alpha/plan.md",
               "chunk_id": "<point id>", "rerank_score": 0.98}]
}
```

| Status | Meaning |
| --- | --- |
| `400` | Invalid JSON or empty `messages` |
| `403` | Blocked by an input rail (`type: guardrails_blocked`) |
| `502` | LLM server unreachable (`code: llm_unavailable`) |

Streaming responses apply input rails and retrieval but not output rails.

### `GET /v1/models`

Lists the configured model (`LLM_MODEL`) in OpenAI format.

---

## Analysis

### `POST /api/compare`

```json
{"a": "alpha", "b": "team-b", "topic": "rate limits", "persist": false}
```

Response:

```json
{
  "a": "alpha", "b": "team-b", "topic": "rate limits",
  "relationship": "disagrees", "confidence": 0.8,
  "summary": "Alpha plans 500; Team B caps at 200.",
  "agreements": ["Both require back-pressure (A1, B2)"],
  "disagreements": [{"a_says": "limit 500", "b_says": "limit 200",
                     "citations": [{"label": "A1", "expert": "alpha", "title": "plan",
                                    "source": "projects/alpha/plan.md", "chunk_id": "<id>"}]}],
  "evidence_a": [{"expert": "alpha", "title": "plan", "source": "...", "chunk_id": "<id>", "text": "..."}],
  "evidence_b": [],
  "edge_id": null
}
```

`relationship` is `agrees`, `disagrees`, `extends`, `unrelated`, or `null` when one side has
no knowledge on the topic (explained in `summary`) or a service is down (`error` field).
With `persist: true` and confidence at least `DISCOVERY_CONFIDENCE_FLOOR`, the result is
stored as a graph edge and `edge_id` is returned.

### `POST /api/review`

```json
{"question": "What is the best way to host the index?"}
```

Review mode ([REVIEW_MODE.md](REVIEW_MODE.md)). Returns `status` (`complete` or `incomplete`), `answer`,
`confidence`, `changed`, `unchanged`, `draft`, `angles`, `positions`, `agreements`, `disagreements`,
`challenges`, `sources`, `calls`, and `text` (the answer, the steps and the `[Sources]` list as one string).
An `incomplete` review has `failed_step` and `reason`, and its `answer` is the first draft. 400: blocked by the
input guardrails; 422: blank question; 502: no draft could be written; 503: search backend down. It can take
minutes.

### `POST /api/judge`

```json
{"claim": "The Alpha go-live is in May", "topic": null, "expert": null, "limit": 6}
```

`topic` retrieves evidence for a different text than the claim; `expert` restricts evidence
to one entity; `limit` is 1-20.

```json
{
  "claim": "The Alpha go-live is in May",
  "verdict": "contradicted", "confidence": 0.85,
  "explanation": "S1 moves go-live to September.",
  "supporting": [],
  "contradicting": [{"label": "S1", "expert": "alpha", "title": "Go-live update",
                     "source": "notes/alpha/...md", "chunk_id": "<id>"}],
  "evidence": [{"expert": "alpha", "title": "...", "source": "...", "chunk_id": "<id>", "text": "..."}]
}
```

`verdict` is `supported`, `contradicted`, `insufficient`, or `null` with an `error` field
(`embedding server unavailable` or `llm unavailable`) when no judgement could be made.

### `POST /api/contradictions/scan`

```json
{"topic": "alpha go-live", "limit": 12, "max_pairs": 10}
```

Retrieves `limit` (2-30) chunks on the topic and checks up to `max_pairs` (1-40) pairs from
different documents. Findings are stored as `contradicts` edges.

```json
{
  "topic": "alpha go-live",
  "count": 1,
  "conflicts": [{
    "subject": "alpha go-live date", "confidence": 0.85, "explanation": "different months",
    "document_a": {"title": "Go-live update", "source": "notes/alpha/...", "modified_at": "...",
                   "claim": "go-live in September", "chunk_id": "<id>"},
    "document_b": {"title": "plan", "source": "projects/alpha/plan.md", "modified_at": "...",
                   "claim": "go-live in May", "chunk_id": "<id>"},
    "edge_id": "<id>", "new": true
  }]
}
```

`new: false` means the conflict was already recorded. `503` if the embedding server is down.

---

## Ingestion

All ingestion paths index content as written (with `PII_REDACTION=true` they redact personal
data first, and `pii_scrubbed` counts what was replaced), chunk to `CHUNK_SIZE` characters and
embed. Details: [INGESTION_GUIDE.md](INGESTION_GUIDE.md).

### `POST /api/ingest/note`

```json
{"text": "Go-live slipped to September.", "entity": "alpha", "entity_type": "project",
 "title": "Go-live update", "check_contradictions": null}
```

`entity_type`: `expert`, `concept` (default), `technique`, `tool`, `dataset`, `model`,
`paper`, `institution`, `project`, `system`, `decision`, `team`, `customer`, `product`,
`document`. `check_contradictions: null` uses `CONTRADICTION_CHECK_ON_INGEST`. If only part of a
long note could be stored, the response also has `missing_chunks`.

```json
{"stored": true, "path": "notes/alpha/20260923T101500-go-live-update.md",
 "document_id": "<id>", "entity": "alpha", "entity_type": "project", "chunks": 1,
 "pii_scrubbed": {}, "contradictions": [], "incomplete": false}
```

`incomplete: true` means the contradiction check could not finish (chat model or Qdrant
unavailable), so an empty `contradictions` list is not a clean result.

`400` for empty text or an unknown `entity_type`. `stored: false` with `error` if embedding or
the database failed.

### `POST /api/ingest/folder/sync`

Runs an incremental sync of the knowledge folder now. Query parameter
`check_contradictions` (`true`/`false`) overrides the configured default.

```json
{"root": "/data/knowledge", "started_at": "...", "finished_at": "...",
 "scanned": 57, "added": 2, "updated": 1, "unchanged": 54, "deleted": 0, "chunks": 11,
 "errors": [{"path": "projects/x/scan.pdf", "error": "..."}], "contradictions": []}
```

### `GET /api/ingest/folder/status`

```json
{"root": "/data/knowledge", "interval_minutes": 15, "files_tracked": 57,
 "last_sync": "...", "last_summary": {"...": "same shape as sync, empty before the first run"},
 "contradiction_checks": {"running": true, "pending": 212, "checked": 41, "failed": 0,
                          "contradictions": 3, "last_error": null}}
```

`contradiction_checks` describes the background checker ([OPERATIONS.md](OPERATIONS.md#contradiction-checks)):
`pending` is the number of documents still waiting for a check (from the manifest), the other counts are for
the current run in this process, and `last_error` is the last failure or the reason the run stopped.

### `POST /api/ingest/documents`

Files are embedded and stored 100 chunks at a time. An `ingested` count below `chunks` means the
rest was not stored. The stored part remains, so remove it before uploading the file again.
Conversation and auto-capture uploads work the same way.

Multipart upload of one file (`.pdf .docx .pptx .xlsx .txt .md .html .csv`).

| Form field | Default | Description |
| --- | --- | --- |
| `file` | required | The document |
| `creator` | `upload` | Entity the document belongs to |
| `title` | file title or name | Title override |

```json
{"filename": "proposal.pdf", "title": "...", "creator": "customer-a", "chunks": 14, "ingested": 14,
 "pii_scrubbed": {"email": 2}, "metadata": {"format": "pdf", "pages": 6}}
```

`400` for unsupported types or files with no text. Uploads are not tracked by folder sync;
uploading the same file twice indexes it twice.

### `POST /api/ingest/conversations`

Multipart upload of an exported conversation.

| Form field | Default | Description |
| --- | --- | --- |
| `file` | required | Claude, ChatGPT, Slack, JSONL or Markdown export |
| `creator` | `conversation` | Entity |
| `title` | file name | Title |
| `fmt` | auto-detected | `claude`, `chatgpt`, `slack`, `jsonl`, `markdown` |

Returns `format`, `messages`, `chunks`, `ingested`, `entities` (tools and concepts mentioned),
`edges` (count of candidate relationships extracted; not stored in the graph) and
`classifications` (chunk types).

The export is stored as written, so speaker labels, usernames and timestamps are searchable.
In JSONL a record with a `role` and text is stored as `role: content` followed by its other fields;
other records are listed field by field, with nested keys written as paths (`input.query`,
`items.2.name`), and lines that are not JSON are stored as they are. The format only decides how `messages` and `edges` are counted.

### `POST /api/ingest/auto-capture`

```json
{"messages": [{"role": "user", "content": "..."}], "creator": "auto-capture",
 "title": "", "source": "auto-capture"}
```

Returns `captured`, `chunks`, `ingested`, `pii_scrubbed`.

### `GET /api/ingest/auto-capture/status`

`enabled`, `messages_captured`, `last_capture`, `started_at` (in-memory; reset on restart).

### `POST /api/ingest/blog`

Scrapes a blog now (outbound internet request). Returns `403` unless `SCRAPE_ENABLED=true`.

Only public `http`/`https` addresses are fetched: URLs, redirects, sitemap and feed entries
that resolve to loopback, private or link-local addresses are refused, and only articles on
the source's own host (with or without `www.`) are indexed. A blog on your intranet cannot
be scraped.

```json
{"url": "https://example.com/blog", "name": "Example", "creator": "example",
 "strategy": "auto", "max_articles": 50}
```

Returns `source`, `discovered`, `extracted`, `ingested`, `skipped`, plus `missing_chunks` when
part of an article could not be stored. The next scrape in the same process fetches that article
again, which duplicates the passages already stored.

### `GET /api/ingest/sources` and `POST /api/ingest/sources`

List or add blog sources for the daily scrape (runs only with `SCRAPE_ENABLED=true`). POST
body: `url`, `name`, `creator`, `strategy` (default `auto`). Sources are stored in
`forge/ingest/sources.json` inside the container and are lost when the image is rebuilt.

---

## Graph

Node and edge objects:

```json
{"id": "<uuid>", "name": "alpha", "node_type": "project", "description": null,
 "metadata": {}, "created_at": "..."}
```

```json
{"id": "<uuid>", "source_id": "<node>", "target_id": "<node>", "edge_type": "contradicts",
 "weight": 1.0, "confidence": 0.85, "source": "auto-discovered", "evidence": ["<chunk id>"],
 "metadata": {"topic": "...", "summary": "..."}, "valid_from": "...", "valid_to": null,
 "created_at": "..."}
```

Node types and edge types are listed in [GRAPH_ALGORITHMS.md](GRAPH_ALGORITHMS.md).
Edge `source`: `manual`, `auto-discovered`, `mined`.

| Method and path | Parameters | Returns |
| --- | --- | --- |
| `POST /api/graph/nodes` | body `name`, `node_type`, `description?`, `metadata?` | `201` node; `400` bad type |
| `GET /api/graph/nodes` | `node_type?`, `q?` (name contains), `limit` (100, max 1000) | `{nodes, count}` |
| `GET /api/graph/nodes/{node_id}` | | node; `404` |
| `PATCH /api/graph/nodes/{node_id}` | body `description?`, `metadata?` | node; `404` |
| `POST /api/graph/edges` | body `source_id`, `target_id`, `edge_type`, `weight` (1.0), `confidence` (1.0), `source` (`manual`), `evidence` ([]), `metadata?` | `201` edge; `400` bad type; `404` missing node |
| `PATCH /api/graph/edges/{edge_id}` | body `weight?`, `confidence?`, `evidence?`, `metadata?` | edge; `400` nothing to update; `404` |
| `DELETE /api/graph/edges/{edge_id}` | | `204`; `404`. Permanent; prefer expiring (MCP `expire_edge`) to keep history |
| `GET /api/graph/traverse` | `node_id`, `depth` (2, 1-10), `edge_types?` (comma-separated), `as_of?` (ISO date) | `{root_id, nodes, edges, depth}` |
| `GET /api/graph/contradictions` | `topic?` | `{contradictions: [{edge_a, edge_b, topic, explanation}], count}` |
| `GET /api/graph/experts-for` | `topic` | `{topic, rankings: [{expert_id, expert_name, topic, score, edge_count}]}` |
| `GET /api/graph/rankings` | `topic` | same as `experts-for` |
| `GET /api/graph/pagerank` | | `{pagerank: [{node_id, name, node_type, score}]}`, highest first |
| `GET /api/graph/communities` | | `{communities: {id: [{node_id, name, node_type}]}, num_communities, total_nodes}` |
| `GET /api/graph/shortest-path` | `source`, `target` (node ids) | `{path: [{node_id, name, node_type}], length, found}` |
| `GET /api/graph/timeline` | `since` (ISO date), `topic?`, `basis?` (`document` default, or `recorded`) | `{since, topic, basis, edges, count}`; each edge adds `event_date` and `date_source` |
| `GET /api/graph/stats` | | `total_nodes`, `total_edges`, `node_type_counts`, `edge_type_counts`, `active_edges`, `expired_edges` |

Graph endpoints return `503` if the graph engine is not initialized.

---

## Dashboard and events

| Method and path | Returns |
| --- | --- |
| `GET /api/dashboard` | `graph` (counts by type, active/expired edges), `knowledge_base` (`total_chunks`, `qdrant_status`), `services` (`guardrails_enabled`, `scheduler_running`, `scheduled_jobs`) |
| `GET /api/experts` | `{experts: [{id, name, slug, description, chunk_count, edge_count, created_at, metadata}]}` for person (`expert`) nodes |
| `GET /api/expert/{slug}` | person detail: `connections` (edge, direction, connected node, validity), `rankings`, `chunk_count`; `404` |
| `GET /api/events` | Server-sent events: `ingest_complete` after document uploads, blog scrapes, conversation uploads, notes and folder syncs that changed something; a heartbeat comment every 15 s |
| `GET /api/events/recent?limit=50` | `{events: [{type, data, timestamp}], total_buffered}` (last 1000 kept in memory) |

---

## MCP

### `POST /mcp`

JSON-RPC 2.0, MCP Streamable HTTP transport with JSON responses. Methods: `initialize`,
`ping`, `tools/list`, `tools/call`. Notifications (no `id`) return `202` with no body.
Batches are accepted. Protocol versions: `2025-06-18`, `2025-03-26`, `2024-11-05`. `GET /mcp`
returns `405` (no server-initiated stream). Tools: [MCP_TOOLS.md](MCP_TOOLS.md).
