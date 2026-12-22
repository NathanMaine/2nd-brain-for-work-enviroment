# Changelog

## Unreleased

## 1.2.0 (2026-12-21)

Compared with the code at tag `before-quality-pass` (the last commit before the quality pass): stored data, document ids and the index are unchanged, so nothing needs re-indexing. New features are additive or off by default (`GET /api/document` is a new read-only route; `RERANK_BACKEND` stays `cross-encoder`). The one removal is the blog scraper (see below). To run the previous code, check out the `before-quality-pass` tag.

### Added (judge reranker: the chat model picks the passages that answer the question)

- New `RERANK_BACKEND=judge` (default `cross-encoder`, so nothing changes unless you set it). Search and chat then take a larger candidate pool (`JUDGE_CANDIDATES`, 100 instead of 30), drop old versions, and ask your chat model to rate the first `JUDGE_MAX_PASSAGES` (30) current passages 0 to 9 for how well each answers the question. The model sometimes writes "Score: 7" rather than "7", so the score is read at the first of the first 5 generated tokens that holds a digit; a reply with no digit there counts as unusable. Passages are ordered by the whole-number score and the existing keyword-blend order breaks ties, because the model rates how well a passage answers, not how authoritative its document is. Old versions are never rated and always come last. It needs no rerank server.
- Failure is safe: a timeout, an HTTP 429 or 5xx (3 tries), a reply that is not a score, or the `JUDGE_DEADLINE` (25 s) makes that search keep the keyword-blend order, with no partial scores. Three searches in a row that hit the deadline or could not reach the server pause the judge for 60 s. A reply the model gives that is not a score does not pause it for other searches. Scores are kept in memory only, never on disk. The conflict check, review and discovery do not use the judge.
- Cost: a search takes longer the first time (repeats are served from memory), because each of up to 30 passages is one short model call, sharing the chat server with answers being written.

### Added (read a whole document)

- `GET /api/document?document_id=...` returns every stored chunk of a document in order. Search returns passages only; a reader such as a research agent needs the surrounding text. It takes the `document_id` from a search result, so no file path is read, and it needs the API token when one is set. `qdrant_client.get_document_chunks` gains `with_vectors=False` (default unchanged) so this route does not read the vectors.

### Changed (code quality pass)

- Lint and CI: `ruff check .` (rules in `pyproject.toml`) and the full test suite run on every push to `main` and on pull requests (`.github/workflows/ci.yml`).
- Removed the unused cuGraph code paths; graph analysis runs on networkx only.
- `content_hash` uses SHA-256. Document ids are unchanged (they are stored), and a test pins them.
- Exceptions are chained (`from exc` / `from None`); broad handlers were narrowed, now log a traceback, or are marked `# noqa: BLE001` with a reason.
- Large functions split into helpers (chat proxy, folder sync, context layers); behaviour unchanged. The dashboard counts chunks per expert in one Qdrant request instead of one per expert.
- MCP tools are declared once with `@tool` in `forge/mcp/tools.py`; the tool list and dispatch are built from it and `tools/list` output is unchanged.
- Auto-capture statistics are read through `get_auto_capture_stats()`.

### Removed (blog scraper)

- The blog scraper is gone: `POST /api/ingest/blog`, `GET` and `POST /api/ingest/sources`, the daily 02:00 scrape job, `SCRAPE_ENABLED`, `SCRAPE_REQUEST_DELAY` and `SCRAPE_REQUEST_TIMEOUT`, `forge/ingest/blog_scraper.py`, `forge/workers/scrape_worker.py` and the unused `BlogSource` model. It was off by default and made outbound internet requests; the knowledge folder, notes, uploads and conversation imports cover the ways content gets in. To index an article, save it into the knowledge folder. A start-up warning appears if `SCRAPE_ENABLED` is still set. Documents and articles already indexed are not affected.

### Changed (conflict check leaves out older versions and archived files)

- The check no longer compares a document with an older version of a file or with anything in an archive folder, and does not check a document that is itself old. An old version disagreeing with the current one is the version history, not a conflict. Existing conflict edges are not changed by the release itself; when such a document is edited later, its old conflicts with an older version or an archived file are retired and not asked about again, as the re-check of old conflicts follows the same rule. Version tags written `v1_4` and differently named copies (for example `_hosted` against `_with_notes`) are not recognised as versions.


### Fixed (conflict check no longer spends model calls on identical passages)

- Two passages with the same text (a copy of a file, or the same file as .docx and .pdf) cannot disagree, but they were the most similar pairs and could fill the 12 model calls per document. They are now skipped before the model is asked, and the next most similar pairs take their place.

### Added (conflict check can read more of a long document)

- New `CONTRADICTION_MAX_CHUNKS` (default 8, unchanged behaviour). The conflict check compared only the first 8 passages of each document, so the rest of a long document was never compared. A larger value picks the 12 most similar pairs from that many passages at the start of the document (a document longer than the setting is still read only up to it), so model calls per document stay capped at 12 and the added cost is local vector searches. It applies to documents checked after the change.

### Changed (golden scoring: per-unit slashes and old figures named as old)

- A slash unit is read like "per": `$317-$347/month` equals `$317 to $347 a month` (`/mo`, `/yr`, `/day`, `/week`, `/hr` too).
- An old figure that the answer names as old (in its own sentence, or under a heading or lead-in line that does) is reported as "quoted but labelled as old" and is no longer counted as a leak or listed as a miss. One unlabelled mention still counts. This makes "old figures stated" lower than in earlier reports for the same answers, so do not compare the rate across the change.

### Changed (chat shows more passages; scoring reads figures by meaning)

- Chat now shows the model **12 passages instead of 8** (`CHAT_PASSAGES`). New `CHAT_MAX_PER_DOCUMENT` (default 0, off) caps passages per file.
- Golden questions match figures by meaning: `$317-$347 per month` equals `$317 to $347 a month`, and a fact can list alternative wordings separated by ` | `. Correct answers that punctuated a figure differently were being scored as misses; an old figure in another punctuation is now also caught.

### Changed (contradiction checks)

- Contradiction checks of a folder sync run **in the background**, one document at a time, and **progress is saved after each document** (graph first, then the manifest). Before, a sync held its lock for the whole backlog (hours for a first index of a few hundred documents), saved only at the end, and a restart started the backlog again. Now a sync returns after ingesting and waits for at most one document's check. `CONTRADICTION_CHECK_BACKGROUND=false` restores the inline behaviour. `GET /api/ingest/folder/status` gains `contradiction_checks`. See `docs/OPERATIONS.md`.

### Added (notes that predate the current version)

- When a passage from a current version is retrieved, unversioned documents last modified before it are flagged `predates_current_version`, labelled in the passage header, ordered after current passages and dropped when enough current ones match (a question that names a version turns it off). See `docs/VERSION_AWARENESS.md`.

### Changed (what the chat model is shown)

- Chat passages carry their document's modified date, are shown newest document first (superseded last), and passages from the newest version of a multi-version document are marked `[CURRENT VERSION ...]` and shown first. The default instruction says that the most recently modified document is current when passages disagree and that a CURRENT VERSION passage is authoritative. This did **not** stop older figures from leaking into some answers; see the limits in `docs/VERSION_AWARENESS.md`.

### Added (golden questions)

- **Golden question sets** (`python -m forge.eval.golden verify|run`): a file of questions with known
  answers, checked against the real files, then asked of a running instance in search, chat or review mode
  and scored by exact text matching (hit rate, facts present, MRR, old figures leaking into answers,
  superseded documents listed without the mark). See `docs/EVALUATION.md`.

### Added (review mode)

- **Review mode** (off by default): `X-NeuralForge-Review: true` on the chat API, `POST /api/review`, the
  `review_question` MCP tool and a dashboard panel. It drafts an answer, searches from three angles, compares
  what each source folder says (older versions as a group of their own), challenges the draft, and returns a
  revised answer with a confidence level, what changed, the steps and the `[Sources]` list. Up to 7 model calls,
  with a time limit; a failed step returns the first draft marked incomplete. See `docs/REVIEW_MODE.md`.

### Changed

- **The timeline dates changes by the documents' modified dates** (`basis=document`, the new
  default) instead of by when an edge was recorded, so indexing an old folder no longer makes
  everything look new. Edges between entities only still use their recorded date; `basis=recorded`
  restores the old behaviour. Results carry `event_date` and `date_source`. Folder sync now keeps
  each document node's `modified_at` current (it stayed at its first value before).

### Added

- **Version awareness** (important where one proposal exists as
  v1.10, v1.11 and v1.12 plus an archive folder). Older versions of a document (same name with a lower
  `vX.Y` tag) and files in `archive`/`superseded`/`deprecated`/`obsolete` folders count as superseded:
  search puts them after current documents or drops them when enough current ones match, the `[Sources]`
  list marks them `(superseded)`, provenance carries a `superseded` flag, and folder sync creates
  `supersedes` edges (newer to older) and keeps them current. A question that names a version still
  finds it. See `docs/VERSION_AWARENESS.md`.
- Every document-backed chat answer ends with a `[Sources]` list naming each source document by
  its path in the knowledge folder, once per document. It was a list of `expert: title` pairs
  (the expert was just the top folder name), missing with guardrails off and on streamed answers.
- **Connect to an organization's own AI API** (`AI_BACKEND=remote`) so no model compute runs on
  the local machine. Chat, embeddings and rerank go to OpenAI-compatible endpoints at
  `LLM_URL`, `EMBED_URL` and `RERANK_URL`, authenticated with `AI_API_KEY` (Bearer by default;
  `AI_AUTH_HEADER` for other headers).
- `AI_HEALTH_PATH` (health probe path, `/v1/models` in remote mode), `LLM_SEND_TEMPLATE_KWARGS`
  (llama.cpp-only request field, off in remote mode); the Qwen embedding query instruction is
  empty by default in remote mode.
- `check_env.sh` remote mode: verifies each model URL answers with the key; no hardware or
  model-file checks.
- `scripts/smoke_test.py` remote mode: reads `.env`, sends the key and model names, skips the
  rerank check when reranking is off.
- `tests/test_remote_backend.py`.
- `docs/HOW_IT_WORKS.md`: how Ask, Search, Compare, Judge, Contradictions, Relationships,
  Communities and influence, Timeline, Notes and Guardrails work, and which steps call the AI
  service; the README capability table gains a "How it works" column linking to it.

### Fixed (found by verifying the first remote-mode version)

- `/health` pinged the model endpoints one after another and Docker's healthcheck called it
  every 30 s, which cost three authenticated calls each time and could time out (3 s per ping
  against a 4 s check) on a slow remote API. The pings now run concurrently and the Docker
  healthcheck uses `/`, which makes no model calls.
- `scripts/smoke_test.py` crashed on `.env` values with inline comments (the style `.env.example`
  shows), and `check_env.sh` mis-read them (`RERANK_ENABLED=true  # note` counted as disabled).
  Both now parse `.env` the way Docker Compose does.
- The smoke test failed embedding services whose vectors are not unit length; Qdrant's Cosine
  metric normalizes on upload, so the norm is now informational and only the size is checked.
- `check_env.sh` now makes one real embeddings call and fails if the returned vector size differs
  from `EMBED_DIM`, instead of leaving that to fail during indexing.
- Usage-and-cost table corrected (chat question also embeds and reranks; non-streaming by default;
  contradiction check can make up to 24 calls per changed document).

### Changed

- Documentation is remote-first: README, setup, configuration, security (what is sent to the AI
  service, API key handling), operations (usage and cost, remote troubleshooting),
  architecture, spec and testing. Running the models locally is now an appendix to the setup
  guide. The code default stays `AI_BACKEND=local`, so existing local installs are unchanged.
- The dashboard footer and API description no longer say "local".
- Remote mode has been exercised only against a mock OpenAI-style server, not a real
  organization's API.

### Documentation

- License changed from Apache 2.0 to MIT (LICENSE, README, design spec).
- Project renamed to Work Brain Trust; clone instructions in the README and setup guide updated.
- README disclaimer reworded as a personal project, not affiliated with any employer.
- Neutral example names in the user guide, API reference, MCP tools guide and
  `examples/kb.py`; the design spec's model section is now headed "Models".

## 1.1.0 (Apple Silicon)

First release of Work Brain Trust, forked from NeuralForge `340b4df`.

### Platform

- Models run natively on Apple Silicon through llama.cpp: Qwen3.6-35B-A3B (chat),
  Qwen3-Embedding-4B (embeddings), Qwen3-Reranker-0.6B (reranking). Replaces NVIDIA NIM,
  Triton and TensorRT-LLM.
- Docker runs only the API and Qdrant; every port binds to `127.0.0.1`.
- Graph analysis on networkx (cuGraph is NVIDIA-only).
- Local guardrails replace NeMo Guardrails.
- `scripts/models.sh`, `scripts/smoke_test.py`, a macOS `check_env.sh`, `examples/kb.py`.

### Added

- Knowledge folder sync: incremental by content hash, handles changes and deletions, maps
  folders to entities (projects, people, teams, systems, customers, products, decisions).
- Notes through `POST /api/ingest/note` and the `add_knowledge` MCP tool.
- Compare (`POST /api/compare`, `compare_experts`) and judge (`POST /api/judge`,
  `judge_claim`).
- Claim-level contradiction detection between documents on ingest and on demand
  (`POST /api/contradictions/scan`, `scan_contradictions`).
- Reranking in a single hybrid retrieval path used by search, chat, MCP and analysis.
- PowerPoint and Excel ingestion; paragraph-, heading- and table-aware Word ingestion.
- Work entity node types: project, system, decision, team, customer, product, document.
- `/health` checks each dependency and reports `degraded` with the failing parts.
- Optional API token (`FORGE_API_TOKEN`), supported by the dashboard, CLI and smoke test.
- Qdrant collection created automatically at startup, with retry and a dimension check.
- Documentation set under `docs/` with coverage tests.

### Fixed (defects present in upstream NeuralForge)

- Vector search used Qdrant's `/points/search`, which is absent from the Qdrant 1.19 API.
- Relationship discovery never saved its results, stored every label as `related_to`, and
  always examined the same first 20 entity pairs.
- The reranker was never called; each request ran three or four separate searches.
- Guardrails silently disabled themselves (NeMo config pointed at NIM and referenced
  undefined actions).
- `uvicorn --workers 4` ran four schedulers writing the same graph files.
- `/health` always reported healthy.
- Contradiction listing paired unrelated agreement edges with contradictions.
- Expired relationships still counted in PageRank, communities and rankings.
- Graph context for chat answers was almost always empty (whole question matched against
  node names).
- Outages were reported as empty results ("no evidence found").
- The MCP endpoint answered notifications with a body and supported only protocol 2024-11-05.
- Graph bootstrap seeded 20 unrelated technology topics.
- Examples called `/api/v1/*` routes that do not exist.

### Removed

- NVIDIA-specific code, configuration and documentation; YouTube and arXiv examples (no
  backing endpoints); unused settings `HOST`, `PORT`, `GRAPH_RELOAD_INTERVAL`.
