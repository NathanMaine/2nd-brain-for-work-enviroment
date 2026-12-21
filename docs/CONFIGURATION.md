# Configuration

Settings are environment variables. For the application, put them in `.env` (read by
`docker compose`) and restart with `docker compose up -d`. For the optional local model
servers, set them when running `scripts/models.sh`. Every variable the code reads is listed
here. `.env` can contain your API key: it is git-ignored, keep it out of version control.

Boolean values accept `true/false`, `1/0`, `yes/no`, `on/off` (case-insensitive).

## Knowledge folder

| Variable | Default | Description |
| --- | --- | --- |
| `KNOWLEDGE_HOST_DIR` | `$HOME/Knowledge` | Folder on the Mac to index. Absolute path, no `~`. Read by `docker-compose.yml` and `check_env.sh`. |
| `KNOWLEDGE_DIR` | `/data/knowledge` | Mount point inside the container. Set by `docker-compose.yml`; do not change. |
| `KNOWLEDGE_SYNC_MINUTES` | `15` | Minutes between folder syncs. `0` disables scheduled sync (manual sync still works). |
| `KNOWLEDGE_MANIFEST` | `data/knowledge_manifest.json` | Sync state file (compose sets `/app/data/knowledge_manifest.json`). |
| `PII_REDACTION` | `false` | Off: documents, notes, uploads and chat are stored and sent to the AI service as written. On: emails, phone numbers, SSNs, card numbers and IP addresses are replaced with `[REDACTED]`. |
| `KNOWLEDGE_SCRUB_PII` | none | Retired and ignored. A warning is logged at start-up if it is still set; use `PII_REDACTION`. |
| `SCRAPE_ENABLED` | none | Retired and ignored: the blog scraper was removed. A warning is logged at start-up if it is still set. |
| `CONTRADICTION_CHECK_ON_INGEST` | `true` | Check each new or changed document and note for conflicts with existing knowledge. |
| `CHAT_PASSAGES` | `12` | How many retrieved passages the chat model is shown. More finds more detail but makes the prompt longer. |
| `CHAT_MAX_PER_DOCUMENT` | `0` | The most passages from one file in a chat answer's context (0 = no cap; the `.docx` and `.pdf` of a file count as one). It stops one spreadsheet or register filling the prompt. Off by default: on the same set it did not raise how many figures reached the model once 12 or more passages were shown. |
| `CONTRADICTION_CHECK_BACKGROUND` | `true` | Run those folder checks after the sync, one document at a time, saving progress after each, instead of inside the sync. A sync then finishes after ingesting and waits for at most one document's check; `false` runs them inside the sync and returns the conflicts in its response. See [OPERATIONS.md](OPERATIONS.md#contradiction-checks). |
| `CONTRADICTION_NEIGHBORS` | `4` | Similar passages from other documents compared per passage. |
| `CONTRADICTION_MAX_CHUNKS` | `8` | How many passages from the start of a document the conflict check compares with other documents. Raise it (for example `40`) so conflicts late in long files are found; model calls per document stay capped at 12 pairs, the extra cost is local vector searches. Applies to checks run after the change. |

## AI backend and credentials

Choose where the models run. `remote` is the primary setup: your organization's hosted API.
The defaults of the model settings below are for `local` (llama.cpp servers on this Mac), so
with `remote` you set the URLs, model names and `EMBED_DIM` yourself.

| Variable | Default | Description |
| --- | --- | --- |
| `AI_BACKEND` | `local` | `remote` = your organization's OpenAI-compatible API, called with `AI_API_KEY`; no model runs on this machine. `local` = llama.cpp servers on this Mac. Any other value stops the API at startup. |
| `AI_API_KEY` | empty | Key for the model endpoints (one key for chat, embeddings and rerank). Sent as `Authorization: Bearer <key>`. Leave empty only if the endpoints need no key. |
| `AI_AUTH_HEADER` | `Authorization` | Header that carries the key. For any other name (for example `api-key`) the raw key is sent without `Bearer`. |
| `AI_HEALTH_PATH` | `/v1/models` (`remote`), `/health` (`local`) | Path requested on each model URL by `/health` and `check_env.sh`. It must return HTTP 200 with your key; a 401, 403 or 404 shows as a failing model. Requested on every `GET /health`; Docker's own healthcheck does not call it. |

What changes with `AI_BACKEND=remote` (each can be overridden by its own variable):

| Behaviour | `remote` | `local` |
| --- | --- | --- |
| Health path (`AI_HEALTH_PATH`) | `/v1/models` | `/health` |
| `chat_template_kwargs` in chat requests (`LLM_SEND_TEMPLATE_KWARGS`) | not sent | sent |
| Query instruction prefix (`EMBED_QUERY_INSTRUCTION`) | empty | Qwen3-Embedding instruction |

## Models (used by the API)

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_URL` | `http://host.docker.internal:8080` | Base URL of the chat API (no `/v1`). Requests go to `{LLM_URL}/v1/chat/completions`. |
| `LLM_MODEL` | `qwen3.6-35b-a3b` | Chat model name sent in each request. With `remote`, the name your API expects. |
| `LLM_TIMEOUT` | `180` | Seconds before an LLM request is abandoned. |
| `REVIEW_MAX_CALLS` | `7` | Most model calls in one review ([REVIEW_MODE.md](REVIEW_MODE.md)); a normal review uses 6. |
| `REVIEW_TIMEOUT` | `900` | Seconds a whole review may take before it stops and returns the first draft. |
| `REVIEW_MAX_TOKENS` | `6000` | Reply length limit for each review step. A reasoning model spends part of it thinking and returns nothing if it runs out, so keep it generous (or turn thinking off, see [REVIEW_MODE.md](REVIEW_MODE.md#speed-and-reasoning-models)). |
| `REVIEW_MAX_PASSAGES` | `24` | Most passages shown to the model in one review prompt. |
| `REVIEW_PASSAGE_CHARS` | `900` | Each passage is cut to this many characters. |
| `REVIEW_MAX_GROUPS` | `6` | Most source groups compared in one review (the ones with the most passages). |
| `LLM_ENABLE_THINKING` | `false` | Qwen3.6 reasoning mode, sent only when `LLM_SEND_TEMPLATE_KWARGS` is true. Slower and uses more tokens; off keeps JSON outputs clean. |
| `LLM_SEND_TEMPLATE_KWARGS` | `true` for `local`, `false` for `remote` | Include the llama.cpp-only `chat_template_kwargs` field in chat requests. Hosted APIs may reject it. |
| `EMBED_URL` | `http://host.docker.internal:8081` | Base URL of the embeddings API. Requests go to `{EMBED_URL}/v1/embeddings`. |
| `EMBED_MODEL` | `qwen3-embedding-4b` | Embedding model name sent in each request (`qwen3-embedding-0.6b` for the local lite profile). |
| `EMBED_DIM` | `2560` | Vector size. Must match the model exactly (2560 for local 4B, 1024 for local 0.6B). With `remote`, the size of your embedding model. |
| `EMBED_QUERY_INSTRUCTION` | empty for `remote`; a retrieval instruction for work questions for `local` | Instruction prefixed to search queries (Qwen3-Embedding format). Leave empty for models that do not use one. |
| `EMBED_BATCH_SIZE` | `16` | Texts per embedding request. |
| `EMBED_TIMEOUT` | `120` | Seconds per embedding request. |
| `EMBED_CACHE_TTL` | `300` | Seconds a query embedding stays cached. |
| `EMBED_CACHE_MAX` | `500` | Maximum cached embeddings. |
| `RERANK_URL` | `http://host.docker.internal:8082` | Base URL of the rerank API. Requests go to `{RERANK_URL}/v1/rerank` (Cohere-style: `model`, `query`, `documents` in; `results[].index` and `relevance_score` out). |
| `RERANK_MODEL` | `qwen3-reranker-0.6b` | Reranker model name. |
| `RERANK_ENABLED` | `true` | `false` skips reranking (results keep vector and keyword order). Set `false` if your API has no rerank endpoint. |
| `RERANK_TIMEOUT` | `60` | Seconds per rerank request. |
| `RERANK_BACKEND` | `cross-encoder` | `judge` makes search and chat use the judge reranker instead: your chat model (`LLM_URL`, `LLM_MODEL`) rates each current passage 0 to 9 for how well it answers the question, and passages are re-ordered by that whole-number score (ties keep the keyword-blend order). It needs no rerank server and works with `RERANK_ENABLED=false`. Old versions are never judged. Background checks (conflict check, discovery, review) are not affected. It adds model calls to every search and chat question, see [Operations](OPERATIONS.md). |
| `JUDGE_CANDIDATES` | `100` | With the judge, how many passages the vector search returns before old versions are removed (at least 20). A larger pool reaches documents the plain search ranks low. |
| `JUDGE_MAX_PASSAGES` | `30` | With the judge, the most current passages rated per search (at least 1); the rest follow in keyword-blend order. This caps the model calls per search. |
| `JUDGE_CONCURRENCY` | `8` | With the judge, how many rating calls run at once across all searches together (at least 1). They share the chat server with answers being written. |
| `JUDGE_DEADLINE` | `25` | With the judge, seconds allowed for all ratings of one search. When it is exceeded, or any rating fails (a timeout, a refused connection or an HTTP 429 or 5xx is tried 3 times; a reply that is not a score, or a request the server refuses, is not retried), the search keeps the keyword-blend order and no partial scores are used. After 3 searches in a row that hit the deadline or could not reach the server, the judge pauses for 60 seconds. In search results and chat sources, `rerank_score` is the judge's 0 to 9 score for the passages it rated and missing for the rest (null in chat sources). |

## Storage

| Variable | Default | Description |
| --- | --- | --- |
| `QDRANT_URL` | `http://qdrant:6333` | Vector database. |
| `QDRANT_COLLECTION` | `neuralforge` | Collection name. Use a new name after changing the embedding model. |
| `QDRANT_STARTUP_ATTEMPTS` | `15` | Attempts (2 seconds apart) to reach Qdrant and create the collection at startup. |
| `DATA_DIR` | `data` | Base directory for notes (`<DATA_DIR>/notes`). The container uses `/app/data`. |
| `GRAPH_DATA_DIR` | `data/graph` | Graph files (`nodes.parquet`, `edges.parquet`). Compose sets `/app/data/graph`. |
| `LOG_DIR` | `data/logs` | Request audit log (`audit.jsonl`). |

## Behaviour

| Variable | Default | Description |
| --- | --- | --- |
| `FORGE_API_TOKEN` | empty | If set, `/api/*`, `/v1/*` and `/mcp` require `Authorization: Bearer <token>`. See [SECURITY.md](SECURITY.md). |
| `FORGE_ALLOWED_HOSTS` | empty | Extra host names the API answers to, comma-separated. `localhost`, `127.0.0.1`, `::1` and `host.docker.internal` are always allowed. Requests with any other `Host`, or writes from an `Origin` that is neither the address being called nor listed here, get 403. |
| `GUARDRAILS_ENABLED` | `true` | Input and output rails. See [GUARDRAILS_GUIDE.md](GUARDRAILS_GUIDE.md). |
| `GUARDRAILS_JUDGE` | `false` | Extra LLM call per chat answer to check it against its sources. |
| `CHUNK_SIZE` | `1200` | Characters per chunk. Changing it affects only documents indexed afterwards. |
| `CHUNK_OVERLAP` | `150` | Characters shared by consecutive chunks. Must be smaller than `CHUNK_SIZE`. |
| `DISCOVERY_INTERVAL_HOURS` | `6` | Hours between relationship discovery runs. |
| `DISCOVERY_PAIRS_PER_RUN` | `20` | Entity pairs examined per run (random sample). |
| `DISCOVERY_CONFIDENCE_FLOOR` | `0.6` | Minimum LLM confidence to record a relationship or contradiction. |
| `BOOTSTRAP_CONCEPTS` | empty | Comma-separated topic nodes created when the graph is empty. `default` = a generic list of 20 technology topics. |

## Local model servers (`scripts/models.sh`, local mode only)

| Variable | Default | Description |
| --- | --- | --- |
| `NF_HOME` | `~/.neuralforge` | Models (`models/`), process ids (`run/`) and logs (`logs/`). |
| `EMBED_PROFILE` | `full` | `full` = Qwen3-Embedding-4B; `lite` = Qwen3-Embedding-0.6B. Must match `EMBED_MODEL` and `EMBED_DIM`. |
| `LLAMA_HOST` | `127.0.0.1` | Address the servers listen on. `0.0.0.0` exposes them to the network. |
| `LLM_CTX` | `32768` | LLM context tokens, shared across parallel slots. |
| `LLM_PARALLEL` | `2` | Concurrent LLM requests. |

Fixed ports: LLM 8080, embeddings 8081, reranker 8082, API 8090, Qdrant 6333.

## Client scripts

| Variable | Used by | Default | Description |
| --- | --- | --- | --- |
| `NEURALFORGE_URL` | `examples/kb.py` | `http://127.0.0.1:8090` | API address. |
| `FORGE_API_TOKEN` | `examples/kb.py`, `scripts/smoke_test.py` | empty | Sent as a Bearer token when set. |
| `SMOKE_LLM_URL` | `scripts/smoke_test.py` | `LLM_URL` when `AI_BACKEND=remote`, else `http://127.0.0.1:8080` | Chat endpoint to test. |
| `SMOKE_EMBED_URL` | `scripts/smoke_test.py` | `EMBED_URL` when remote, else `http://127.0.0.1:8081` | Embedding endpoint to test. |
| `SMOKE_RERANK_URL` | `scripts/smoke_test.py` | `RERANK_URL` when remote, else `http://127.0.0.1:8082` | Reranker to test. |
| `SMOKE_API_URL` | `scripts/smoke_test.py` | `http://127.0.0.1:8090` | API to test. |
| `EMBED_DIM` | `scripts/smoke_test.py` | `2560` | Expected embedding size. |

`scripts/smoke_test.py` also reads `.env` in the repository root (values already in the environment win), so with `AI_BACKEND=remote` it uses the same URLs, model names, `AI_API_KEY`, `AI_AUTH_HEADER` and `AI_HEALTH_PATH` as the application.

## Common changes

**Connect to your organization's API.** In `.env`:

```bash
AI_BACKEND=remote
LLM_URL=https://<your-ai-host>
LLM_MODEL=<chat model name>
EMBED_URL=https://<your-ai-host>
EMBED_MODEL=<embedding model name>
EMBED_DIM=<its vector size>
QDRANT_COLLECTION=brain_<embedding-model>
AI_API_KEY=<your key>
RERANK_ENABLED=false
```

Then `bash check_env.sh` and `docker compose up -d`. If the API wants the key in a header other
than `Authorization: Bearer`, set `AI_AUTH_HEADER`. If your API has no `/v1/models`, set
`AI_HEALTH_PATH` to a path it serves. Changing `EMBED_MODEL` or `EMBED_DIM` on an existing
install needs a new collection and a full re-index (steps under the lite-model change below).

**Lower memory (lite embedding model, local mode).** Switching embedding models needs a new collection
and a full re-index of the folder (steps below).

```bash
EMBED_PROFILE=lite scripts/models.sh download
EMBED_PROFILE=lite scripts/models.sh restart
```

Then in `.env`:

```bash
EMBED_MODEL=qwen3-embedding-0.6b
EMBED_DIM=1024
QDRANT_COLLECTION=neuralforge_lite
```

Delete the folder sync state so every file is re-indexed into the new collection, then
restart:

```bash
docker compose exec neuralforge rm -f /app/data/knowledge_manifest.json
docker compose up -d
```

Notes added through the API or MCP are not re-indexed by folder sync. Their Markdown files
remain in `/app/data/notes`; re-add any you need with `examples/kb.py note`, or copy them
into the knowledge folder.

**Require a token.** Add `FORGE_API_TOKEN=<long random string>` to `.env`, run
`docker compose up -d`, and give the token to your clients.
