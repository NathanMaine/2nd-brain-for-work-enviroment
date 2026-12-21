# Testing

Three layers of verification:

| Layer | Needs | Proves |
| --- | --- | --- |
| Test suite (`tests/`) | Python 3.12 and `requirements.txt`; no models, no Docker | The code: routing, retrieval, sync, analysis, guardrails, MCP, graph algorithms, API contracts, documentation coverage |
| Container test (`scripts/container_test/run.py`) | Docker and about 2 GB of free disk; no models or keys | The image, `docker-compose.yml` and a real Qdrant work together |
| Live smoke test (`scripts/smoke_test.py`) | Your AI service endpoints and key (or local model servers), and the running containers | This installation: real model behaviour, key and URL correctness, end-to-end round trip |

Run the test suite and the live smoke test after setup and after any upgrade, model change or
configuration change. Run the container test before deploying a code change.

## Test suite

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt ruff==0.17.6
ruff check .
python -m pytest -q
```

Runs in under 10 seconds. External services are never contacted:

- Model endpoints are replaced with `httpx.MockTransport` handlers that assert the exact
  request payloads and headers (API key header, thinking switch, query instruction, rerank body).
- `tests/fakes.py` provides an in-memory Qdrant and a deterministic bag-of-words embedder, so
  the real pipeline code runs end to end: folder sync, hybrid retrieval, compare, judge,
  contradiction detection and notes.
- LLM verdicts are scripted per test.
- `tests/conftest.py` disables the live reranker and makes startup try Qdrant only once.

| Area | Main test files |
| --- | --- |
| Model clients | `test_model_clients.py`, `test_embeddings.py` |
| Hosted-API mode (`AI_BACKEND`, key headers, health path, llama-only fields omitted) | `test_remote_backend.py` |
| Remote-mode hardening (concurrent `/health`, Docker healthcheck, `.env` parsing, smoke-test checks) | `test_remote_hardening.py` |
| Retrieval, sync, notes, compare, judge, contradictions | `test_knowledge_pipeline.py` |
| Graph engine and algorithms | `test_graph_engine.py`, `test_graph_store.py`, `test_graph_models.py`, `test_discovery.py` |
| API routes, auth, health | `test_api_*.py`, `test_proxy.py`, `test_startup.py` |
| MCP protocol and tools | `test_mcp.py` |
| Guardrails | `test_guardrails.py`, `test_middleware_guardrails.py`, `test_pii_scrubber.py` |
| Document formats | `test_document_loader.py` |
| Qdrant client | `test_qdrant_client.py` |
| Documentation coverage | `test_docs.py` |

`test_docs.py` fails if any HTTP route, configuration variable, MCP tool, CLI command, node
type or edge type is missing from the documentation, or if any relative link in the
documentation is broken.

## Container test

```bash
python3 scripts/container_test/run.py          # build, test, remove
python3 scripts/container_test/run.py --keep   # leave the stack running on port 18090
python3 scripts/container_test/run.py --down   # remove a kept stack
```

Builds the working tree with `docker-compose.yml` as a separate compose project (`nfsmoke`), so
your own containers, volumes, `.env` and `data/` are not used. A small stand-in server answers the
chat and embedding calls. It checks access controls, that content is stored as written, a document
of more than 10,000 passages with a contradiction, memory use, restart, the backup and restore
steps in [OPERATIONS.md](OPERATIONS.md#backups), file deletion, and the test suite on Linux.
The first build downloads the base images and Python packages.

## Live smoke test

```bash
python3 scripts/smoke_test.py            # model endpoints + API health (read-only)
python3 scripts/smoke_test.py --write    # also a note -> search -> judge round trip
python3 scripts/smoke_test.py --models-only
```

| Check | Passes when |
| --- | --- |
| model servers | Each enabled endpoint answers `AI_HEALTH_PATH` with HTTP 200 (using `AI_API_KEY`); `/health` in local mode |
| embedding dimension | Vectors have `EMBED_DIM` dimensions. Unit length is printed for information only: Qdrant's Cosine metric normalizes on upload |
| embedding query/doc ordering | A query (with the instruction, if one is set) is closer to a relevant passage than an irrelevant one by more than 0.05 |
| reranker ordering | The reranker scores a relevant passage above an irrelevant one. Skipped when `RERANK_ENABLED=false` |
| LLM JSON, no reasoning text | The chat model returns valid JSON with the right answer and no reasoning text; reports generation speed when the server provides it |
| API health | `/health` is `healthy`, which proves the container reaches the model endpoints |
| note -> search -> judge (`--write`) | A stored note is found by search and the judge rates a matching claim `supported` |

With `AI_BACKEND=remote` the smoke test reads `.env` in the repository root, so it tests the same URLs, models and key as the application. Exit code is `0` only if every check passes. `--write` leaves one note under the entity
`nf-smoke-test`; see [OPERATIONS.md](OPERATIONS.md#remove-a-note-or-entity) to remove it.

## What no layer covers

- Whether your AI service's logging, retention and rate limits suit your documents and folder size ([SECURITY.md](SECURITY.md#what-is-sent-to-the-ai-service)).
- Answer quality on your own documents. Spot-check answers against their `[Sources]`.
- Precision and recall of contradiction detection. It is LLM-judged and bounded to 12
  passage pairs per changed document.
- Performance under many concurrent users (designed for one).
