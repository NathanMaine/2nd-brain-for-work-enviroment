# Operations

## Daily use

| Task | Command |
| --- | --- |
| Start after a reboot | Nothing to do: the containers restart on their own (local mode: also `scripts/models.sh start`) |
| Status of everything | `curl -s 127.0.0.1:8090/health` (local mode: also `scripts/models.sh status`) |
| Check the AI connection and key | `bash check_env.sh` |
| Stop everything | `docker compose down` (local mode: also `scripts/models.sh stop`) |
| Restart the API only | `docker compose restart neuralforge` |
| Re-index the folder now | `python3 examples/kb.py sync` |
| Last sync result | `curl -s 127.0.0.1:8090/api/ingest/folder/status` |

## Logs

| Log | Location |
| --- | --- |
| API | `docker compose logs -f neuralforge` |
| Qdrant | `docker compose logs -f qdrant` |
| AI service calls | In the API log: `docker compose logs neuralforge`. Failed calls log `LLM HTTP <status>`, `Embedding HTTP <status>` or `Rerank HTTP <status>`; the AI service's own logs belong to its operator |
| Local model servers (local mode only) | `scripts/models.sh logs llm` (or `embed`, `rerank`); files in `~/.neuralforge/logs/` |
| Request audit (every request: time, method, path, query string, status, latency) | `/app/data/logs/audit.jsonl` in the container: `docker compose exec neuralforge tail /app/data/logs/audit.jsonl` |

## Where data lives

| Data | Location | Rebuildable? |
| --- | --- | --- |
| Your documents | The knowledge folder on the Mac | It is the source |
| Vectors and chunk text | Docker volume `neuralforge_qdrant-data` | Yes, from the folder (not notes, see below) |
| Graph (entities, relationships, contradictions) | `neuralforge_forge-data` volume, `/app/data/graph/` | Partly: folder links rebuild; discovered relationships and contradictions do not |
| Notes | `neuralforge_forge-data`, `/app/data/notes/` | No: back up |
| Folder sync state | `neuralforge_forge-data`, `/app/data/knowledge_manifest.json` | Yes (delete it to force a full re-index) |
| Models (local mode only) | `~/.neuralforge/models` | Yes (`scripts/models.sh download`) |
| API key | `.env` in the cloned folder | No: keep a copy in your password manager; do not back it up to shared storage |

## Backups

Back up the application data volume (graph, notes, sync state). This copies it to a folder on
the Mac without extra tools:

```bash
mkdir -p ~/neuralforge-backups
docker compose cp neuralforge:/app/data ~/neuralforge-backups/data-$(date +%Y%m%d)
```

Restore:

Stop the API first. On shutdown it writes its in-memory graph to disk, so copying into a
running container and restarting overwrites what you just restored.

```bash
docker compose stop neuralforge
docker cp ~/neuralforge-backups/data-YYYYMMDD/. neuralforge-api:/app/data
docker compose run --rm --no-deps -u root neuralforge chown -R forge:forge /app/data
```

If the vector database is empty or was also lost (for example after `docker compose down -v`),
delete the restored sync state so every file is indexed again. Skip this when the vector
database is intact, or when you restore a Qdrant snapshot taken at the same time.

```bash
docker compose run --rm --no-deps -u root neuralforge rm -f /app/data/knowledge_manifest.json
```

Then start the API:

```bash
docker compose start neuralforge
```

Notes, uploads, conversation imports, and auto-captured text are not rebuilt
from the folder. To keep their vectors, snapshot the vector database as well.

## Maintenance access to Qdrant

Qdrant has no authentication, so its port is not published. The `curl` commands below that use
`127.0.0.1:6333` need it opened first, and closed again afterwards:

```bash
docker compose -f docker-compose.yml -f docker-compose.qdrant-port.yml up -d qdrant
# ... run the commands ...
docker compose up -d qdrant
```

While it is open, a web page in your browser may be able to reach it, so keep it brief.

To snapshot the vectors:

```bash
curl -s -X POST 127.0.0.1:6333/collections/neuralforge/snapshots
docker compose cp qdrant:/qdrant/snapshots ~/neuralforge-backups/qdrant-$(date +%Y%m%d)
```

## Remove a note or entity

There is no delete endpoint for indexed content. To remove everything indexed for an entity
(for example the smoke test's `nf-smoke-test`):

```bash
# 1. Delete its chunks from the vector database
curl -s -X POST 127.0.0.1:6333/collections/neuralforge/points/delete \
  -H 'content-type: application/json' \
  -d '{"filter": {"must": [{"key": "creator", "match": {"value": "nf-smoke-test"}}]}}'

# 2. Delete its note files
docker compose exec neuralforge rm -rf /app/data/notes/nf-smoke-test

# 3. Expire its graph relationships (keeps history), or delete them
curl -s "127.0.0.1:8090/api/graph/nodes?q=nf-smoke-test"
#    then for each edge of those nodes: DELETE /api/graph/edges/{edge_id}
```

Graph nodes cannot be deleted through the API. Expired relationships are ignored by
rankings, PageRank, communities and answer context, so a node whose relationships are all
expired has no effect on results; it still appears in node listings.

To remove one folder document, delete or move the file; the next sync removes its chunks and
expires its relationships.

## API usage and cost

In remote mode every indexing and question step is a call to your organization's AI service,
which may meter, rate-limit or bill by tokens. These are the sources of calls, from the code
and the defaults:

| Source | Calls | Controls |
| --- | --- | --- |
| Indexing a document | One embeddings request per `EMBED_BATCH_SIZE` (16) passages of up to `CHUNK_SIZE` (1200) characters | `EMBED_BATCH_SIZE`, `CHUNK_SIZE` |
| First sync of a folder | The above for every supported file | start with a small folder, or one subfolder |
| Changed document | Re-embeds the changed file; plus contradiction check chat calls: up to 12 passage pairs per changed document, each with at most 2 attempts (so up to 24 calls) | `CONTRADICTION_CHECK_ON_INGEST` |
| Search | One embeddings request per new query (cached for `EMBED_CACHE_TTL` seconds), plus one rerank request if enabled. With `RERANK_BACKEND=judge`: instead up to `JUDGE_MAX_PASSAGES` (30) short chat requests (one per passage, `JUDGE_CONCURRENCY` at a time, repeats served from memory), which adds seconds to the search | `RERANK_ENABLED`, `RERANK_BACKEND`, `JUDGE_MAX_PASSAGES` |
| Chat question | One embeddings request for the question (cached), one rerank request if enabled (or, with `RERANK_BACKEND=judge`, up to `JUDGE_MAX_PASSAGES` short chat requests), then one chat request (streamed only if the client asks for streaming); one more chat request with `GUARDRAILS_JUDGE=true` | `RERANK_ENABLED`, `RERANK_BACKEND`, `GUARDRAILS_JUDGE` |
| Background discovery | Up to `DISCOVERY_PAIRS_PER_RUN` (20) entity pairs every `DISCOVERY_INTERVAL_HOURS` (6): per pair two searches (the topic is embedded once and cached; one rerank request per search if enabled) and at most 2 chat attempts | `DISCOVERY_INTERVAL_HOURS`, `DISCOVERY_PAIRS_PER_RUN` |
| `GET /health` | One small request to each model URL's `AI_HEALTH_PATH` (no document text), each time it is called by you or a monitor. Docker's own healthcheck uses `/` and makes no model calls | do not poll `/health` frequently |
| A wrong `EMBED_DIM` | Every sync sends each file that failed to index for embedding again, so a permanent misconfiguration keeps making calls every `KNOWLEDGE_SYNC_MINUTES` | run `bash check_env.sh`: it calls the embeddings API and compares the size |
| Changing `EMBED_MODEL` or `EMBED_DIM` | Re-embeds the whole folder | do it deliberately |

Suggestions (not requirements): for a large first index, set
`CONTRADICTION_CHECK_ON_INGEST=false` first and run `python3 examples/kb.py scan "<topic>"`
afterwards, and ask your platform team for the rate limits and quota that apply to your key.
Documents indexed while the contradiction check is off are not checked.

### Contradiction checks

A check makes up to 24 model calls per document, one after another, so the first index of a large folder can take hours on a slow model. By default (`CONTRADICTION_CHECK_BACKGROUND=true`) a folder sync ingests, saves, and returns; a worker then checks the pending documents one at a time. After each document the graph and then the manifest are saved, so a restart loses at most the document in progress. The sync lock is held only while one document is checked, so a sync that starts meanwhile waits for at most one document.

- Watch it: `GET /api/ingest/folder/status` shows `contradiction_checks` (`pending`, `checked`, `failed`, `last_error`).
- Each document is tried once per run. A document whose check failed stays pending and is tried again by the next sync (every `KNOWLEDGE_SYNC_MINUTES`). Three documents failing completely in a row (the model is down) stop the run; the next sync starts it again.
- A sync's own response no longer lists the conflicts found by the background worker; find them with the contradictions endpoints. Set `CONTRADICTION_CHECK_BACKGROUND=false` to run the checks inside the sync as before.

If your service rate-limits you, failed calls show up in the API log as
`Embedding HTTP 429` (or the status you get). A file whose embeddings all fail is listed in
`GET /api/ingest/folder/status` with `embedding or Qdrant upsert failed` and is retried on the
next sync. Raise `KNOWLEDGE_SYNC_MINUTES` to space the retries out, and ask for a higher limit.
If the service rejects large requests (`HTTP 400` or `413`), lower `EMBED_BATCH_SIZE`; that sends
more, smaller requests, so it does not help with rate limits.

## Upgrades

```bash
git pull
docker compose up -d --build
python3 -m pytest              # optional, needs requirements.txt installed
python3 scripts/smoke_test.py
```

If an upgrade changes `EMBED_MODEL` or `EMBED_DIM`, follow the model switch steps in
[CONFIGURATION.md](CONFIGURATION.md#common-changes).

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `/health` problems include `llm`, `embedding` or `reranker` (remote mode) | Wrong URL, key rejected, health path missing, network or VPN down | `bash check_env.sh` names the reason per URL: 401/403 = key or `AI_AUTH_HEADER`; 404 = set `AI_HEALTH_PATH`; no response = network/VPN/URL (base URL only, no `/v1`) |
| `/health` problems include `llm`, `embedding` or `reranker` (local mode) | Model server not running | `scripts/models.sh status`; `scripts/models.sh start`; check `scripts/models.sh logs <name>` |
| `/health` is healthy but answers are empty or errors appear in the log | The probe path works but the real endpoint rejects the request: wrong model name, unsupported field, or a different path | `docker compose logs neuralforge`: look for `LLM HTTP 400/404` and the message after it. Check `LLM_MODEL`, `EMBED_MODEL`; set `LLM_SEND_TEMPLATE_KWARGS=false`; run `python3 scripts/smoke_test.py` |
| Files stay in the sync errors with `embedding or Qdrant upsert failed`, or search errors | Most often `EMBED_DIM` does not match the embedding model (Qdrant rejects vectors of another size) | `bash check_env.sh` reports `embedding size ... EMBED_DIM=`. Set `EMBED_DIM` to the real size, use a new `QDRANT_COLLECTION`, re-index ([CONFIGURATION.md](CONFIGURATION.md#common-changes)) |
| `Embedding HTTP 429` or `LLM HTTP 429` | The AI service is rate-limiting | See [API usage and cost](#api-usage-and-cost) |
| Local mode: `scripts/models.sh status` says healthy but `/health` does not | The container cannot reach the Mac's `127.0.0.1` (for example with Colima instead of Docker Desktop) | Use Docker Desktop, or run `LLAMA_HOST=0.0.0.0 scripts/models.sh restart` and make sure the macOS firewall blocks inbound connections from other machines |
| `/health` problem `qdrant` | Qdrant container stopped | `docker compose up -d`; `docker compose logs qdrant` |
| `/health` problem `qdrant_collection_dimension` | `EMBED_DIM` or `EMBED_MODEL` changed but the collection was built with the old size | Set a new `QDRANT_COLLECTION` and re-index ([CONFIGURATION.md](CONFIGURATION.md#common-changes)) |
| A file is not searchable | Unsupported format, empty or online-only (OneDrive placeholder), scanned PDF without text, or still waiting for the next sync | `GET /api/ingest/folder/status` lists errors; mark the folder "Always Keep on This Device"; run `kb.py sync` |
| `docker compose up` fails on `env_file` | Docker Compose older than 2.24 | Update Docker Desktop |
| Local mode: `scripts/models.sh start`: LLM exits during load | Not enough free GPU memory | Close memory-heavy apps; lower `LLM_CTX` (for example `16384`); use `EMBED_PROFILE=lite` |
| Answers are slow | Long prompts or several concurrent requests | Lower `max_tokens`; keep `GUARDRAILS_JUDGE=false`; `LLM_PARALLEL=1` gives each request the whole context |
| Port already in use | Another service on 8090 or 6333 (local mode also 8080-8082) | `lsof -nP -iTCP:<port> -sTCP:LISTEN`, stop it |
| Answers ignore a recent note | Retrieval ranked other passages higher | Confirm it is indexed with `kb.py search "<words from the note>" --expert <entity>`; mention the entity by name in the question |
| Dashboard asks for a token | `FORGE_API_TOKEN` is set | Enter it once per browser session |
| Contradiction flagged that is not real | LLM misjudgement | Expire the edge (MCP `expire_edge` or `DELETE /api/graph/edges/{id}`) |

## Reset everything

Deletes vectors, graph, notes and sync state. The knowledge folder, `.env` and any local models are untouched. The next sync re-embeds the whole folder through your AI service.

```bash
docker compose down -v
docker compose up -d
```
