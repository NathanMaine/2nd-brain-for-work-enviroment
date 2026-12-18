# Security and data handling

## Summary

| Question | Answer |
| --- | --- |
| Does any content leave the computer? | **With `AI_BACKEND=remote` (the primary setup): yes.** Document text, questions and retrieved passages are sent to the AI service you configure ([what exactly](#what-is-sent-to-the-ai-service)). With `AI_BACKEND=local` nothing does. Optional blog scraping (`SCRAPE_ENABLED`, off by default) also makes outbound requests. |
| What stays on the computer? | The vector database, knowledge graph, notes, sync state and audit log ([Data at rest](#data-at-rest)). |
| Who can reach Work Brain Trust itself? | Only processes on the same computer. Every port binds to `127.0.0.1`. |
| Can it change my documents? | No. The knowledge folder is mounted read-only. |
| Is personal data redacted? | **No, by default.** Content is stored and sent to the AI service as written. `PII_REDACTION=true` turns on pattern-based redaction (see below). |
| Is there access control? | Optional single shared token (`FORGE_API_TOKEN`). No per-user permissions. |
| Are questions logged? | Yes, in the local request audit log (see below). Whether your AI service logs requests is up to that service. |

## What is sent to the AI service

Applies when `AI_BACKEND=remote`. Each row is a call from the API container to a URL you set
in `.env`.

| When | What is sent | Endpoint |
| --- | --- | --- |
| A document is indexed or changes (folder sync, upload, note, conversation import, auto-capture) | The text of each passage, as written (redacted only with `PII_REDACTION=true`) | `EMBED_URL` embeddings |
| You search (dashboard, `kb.py search`, MCP search tools, chat retrieval) | Your query text as typed | `EMBED_URL` embeddings; and `RERANK_URL` rerank, with the candidate passages, when reranking is on |
| You ask a question (`/v1/chat/completions`) | Every message in the request and the retrieved passages | `LLM_URL` chat |
| You run compare, judge or a contradiction scan | The topic or claim as typed plus retrieved passages | `LLM_URL` chat |
| A document is added or changes (`CONTRADICTION_CHECK_ON_INGEST=true`) | Passages from the new text and the nearest passages of other documents | `LLM_URL` chat |
| Every `DISCOVERY_INTERVAL_HOURS` | Passages for sampled pairs of entities | `LLM_URL` chat |
| Each chat answer, if `GUARDRAILS_JUDGE=true` | The answer and its sources | `LLM_URL` chat |
| Each `GET /health` call | Nothing from your documents: an authenticated `GET` on each model URL's `AI_HEALTH_PATH`. `/health` needs no token, so any local process can trigger these calls | each model URL |

In every case the API key goes along as a request header. The project cannot see what the AI
service does with these requests: whether it logs, retains or trains on them, and who can read
those logs, is a question for your AI platform team. Get that answer before indexing sensitive
documents.

Use `https://` URLs. The API does not refuse `http://`, and over plain HTTP your key and
document text are sent unencrypted.

## Network exposure

| Component | Listens on | Reachable from |
| --- | --- | --- |
| API, dashboard, MCP | `127.0.0.1:8090` | this computer |
| Qdrant (vector database) | not published | the API container only. No authentication: opening it with `docker-compose.qdrant-port.yml` lets local processes, and possibly web pages, read and delete the index |
| Local LLM, embedding, reranker servers (local mode only) | `127.0.0.1:8080-8082` (`LLAMA_HOST`) | this computer; no authentication |

Setting `LLAMA_HOST=0.0.0.0` or editing the port bindings in `docker-compose.yml` exposes
these services to the network without authentication. Do not do this on shared or public
networks.

Outbound connections:

| When | Destination |
| --- | --- |
| Installation | Docker Hub (`python:3.12-slim`, `qdrant/qdrant`), PyPI for the tests; with local models also Homebrew and Hugging Face (model files) |
| Remote mode, during use | The `LLM_URL`, `EMBED_URL` and (if enabled) `RERANK_URL` hosts you configure |
| `SCRAPE_ENABLED=true` (scheduled or `POST /api/ingest/blog`) | The blog URLs you configure and pages they link to on the same host; private and loopback addresses are refused |
| Local mode, during use | Nothing: no AI or cloud API is contacted |

## The API key

- `AI_API_KEY` lives in `.env` in plain text, and Docker passes it to the container as an
  environment variable (visible with `docker inspect`). It is not written to the request audit
  log, which records only paths and query strings. Protect the file and the computer with
  disk encryption and normal account security.
- `.env` is git-ignored. Do not commit it, paste it into issues, or share the folder it is in.
- Use a key scoped to what this tool needs, ask for a separate key per user, and rotate it
  if the file is exposed. Anyone who can read `.env` can call your AI service as you.
- `GET /health` and the dashboard never return the key.

## Data at rest

All stored data is unencrypted on local disk, protected by macOS account security and
FileVault if enabled.

| Data | Location | Contains |
| --- | --- | --- |
| Vectors and chunk text | Docker volume `neuralforge_qdrant-data` | Full text of every indexed passage |
| Graph | `neuralforge_forge-data:/app/data/graph` | Entity and document names, relationships, contradiction summaries with quoted claims |
| Notes | `neuralforge_forge-data:/app/data/notes` | Original note text |
| Audit log | `neuralforge_forge-data:/app/data/logs/audit.jsonl` | Every request's path and query string (search questions included), status, latency, client address. Not rotated. |
| Sync state | `neuralforge_forge-data:/app/data/knowledge_manifest.json` | File paths, hashes, sizes |
| Models (local mode only) | `~/.neuralforge/models` | Public model weights |
| Model server logs (local mode only) | `~/.neuralforge/logs` | Server diagnostics |

Chat messages sent to `/v1/chat/completions` are not stored, apart from their request line
in the audit log (method and path; the message body is not logged).

## PII redaction

**Off by default.** Documents, notes, uploads, conversation imports, auto-capture, blog
articles and chat messages are stored and sent to the AI service exactly as written, including
any personal data in them. This suits a deployment on a secure network that needs the real
content. If your AI service is outside that network, the data leaves it.

`PII_REDACTION=true` replaces the following with `[REDACTED]`, on every ingestion path and in
chat messages. Requests sent with `X-NeuralForge-Bypass: true` are passed through unredacted.

| Detected | Pattern |
| --- | --- |
| Email addresses | `name@domain.tld` |
| Phone numbers | North American formats, optional `+1` |
| US Social Security numbers | `123-45-6789` |
| Payment card numbers | 16 digits in groups of 4 |
| IP addresses | IPv4 |

With redaction on, a bare 10-digit number counts as a phone number, so IDs, Unix timestamps and
IP addresses in chat and tool results are replaced too. Names, addresses, non-US identifiers,
account numbers and free-text personal details are **not** detected, and note files keep the
original text. Changing the setting does not rewrite content that is already indexed.

## Access control

- With no token, any process on the Mac can call the API, including other local apps. Set
  `FORGE_API_TOKEN` to require a token on `/api/*`, `/v1/*` and `/mcp`.
- Web pages are kept out with or without a token: a request whose `Host` is not a local name
  is refused (this stops DNS rebinding); a write must come from the dashboard's own origin
  (another web app on this computer, on another port, is refused); and an API request the
  browser marks as cross-origin (`Sec-Fetch-Site`) is refused, reads included. Add other names
  with `FORGE_ALLOWED_HOSTS` (also needed behind a reverse proxy that rewrites `Host`).
- The token is a single shared secret, compared in constant time. `GET /api/events` also
  accepts it as a query parameter (browsers cannot send headers on event streams); the audit
  log masks it as `token=***`.
- `/health`, `/docs`, `/openapi.json` and the dashboard page do not require the token. They
  expose status and the API schema, not content.
- There is no SharePoint permission trimming: anyone who can use the API can read everything
  in the mounted folder. It is designed for one person's own documents.

## Model and prompt safety

- Remote mode: which models answer is decided by your AI service. Use only a service your
  organization has approved for the documents you index.
- Local mode: Qwen3.6, Qwen3-Embedding and Qwen3-Reranker are open-weight models published by
  Alibaba's Qwen team, run entirely offline. Check whether your organization restricts which
  model providers may be used, including offline.
- Documents can contain text that tries to instruct the model (indirect prompt injection).
  The input rail only screens the user's question. Treat answers as drafts and check the
  cited sources.
- Contradiction findings, comparisons and verdicts are LLM judgements and can be wrong.

## Container hardening

- The API container runs as an unprivileged user (`forge`, uid 1000) with a 3 GB memory
  limit; Qdrant has a 2 GB limit.
- Python dependencies are pinned to exact versions in `requirements.txt`; the Qdrant image is
  pinned to `v1.19.1`.

## Reporting a problem

Open an issue in this repository, or contact the repository owner directly for anything
sensitive. Never include `.env` contents, API keys or document text in an issue.
