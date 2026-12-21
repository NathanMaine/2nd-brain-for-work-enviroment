# Work Brain Trust

![Work Brain Trust: a pile of versioned documents sorted so the current one rises, older versions are stamped superseded, and the answer links to cited sources](assets/banner.jpeg)

**A version-aware, source-cited knowledge sidecar for messy document folders. It answers questions
with a list of the source documents, tells current versions from superseded ones, and flags documents
that conflict. It runs on any OpenAI-compatible AI service: your organization's gateway, or models you
host yourself with vLLM, Ollama, LM Studio or llama.cpp.**

Point it at a folder you maintain (for example a OneDrive or SharePoint library synced to your
computer). It reads the documents, builds a searchable index and a graph of the projects, people,
teams and systems they describe, and answers questions with a list of the source documents. Chat,
embedding and (optionally) rerank requests go to the OpenAI-compatible service you choose, using an
API key if it needs one. It also answers on an OpenAI-compatible endpoint and exposes MCP tools, so
chat clients such as Open WebUI and MCP clients such as Claude Code can use it as a source-grounded
layer over your documents ([connecting clients](docs/SETUP.md)).

You choose where the models run:

| Where the models run | How | Data leaves your network? |
| --- | --- | --- |
| Your organization's AI gateway | `AI_BACKEND=remote`, the gateway URLs and your API key | Yes, to that service |
| A server you host on your network (vLLM, Ollama, LM Studio, llama.cpp) | `AI_BACKEND=remote`, the URLs of your server, no key if it needs none | No |
| This Mac, through llama.cpp | `AI_BACKEND` unset ([local models](#local-models-optional)) | No |

> Personal project maintained by NathanMaine. Not affiliated with or supported by any employer.
> Indexing sends your document text to the AI service you configure. Before you use it with work
> data, confirm your organization allows that for the documents involved and that the service you
> point it at is approved for them.

## Where things run

```mermaid
flowchart LR
    subgraph YOU["Your computer"]
        direction TB
        KF[("Knowledge folder<br/>OneDrive or SharePoint sync<br/>mounted read-only")]
        subgraph DOCKER["Docker, bound to 127.0.0.1"]
            direction TB
            API["Work Brain Trust API :8090<br/>ingest, search, chat, review<br/>graph analysis, guardrails"]
            QD[("Qdrant<br/>passage vectors and text")]
            GR[("Knowledge graph<br/>Parquet files")]
        end
        CL["Dashboard, chat clients,<br/>Claude Code (MCP), REST, CLI"]
    end
    subgraph AI["OpenAI-compatible AI service<br/>company gateway, or your own vLLM,<br/>Ollama or llama.cpp server"]
        direction TB
        LLM["Chat model<br/>answers, compare, judge, review"]
        EMB["Embedding model<br/>text to vectors"]
        RR["Rerank model<br/>optional"]
    end
    KF --> API
    CL <--> API
    API <--> QD
    API <--> GR
    API <-->|"HTTP(S), API key if needed"| AI
```

The vector database, graph, notes, sync state and audit log stay on your machine. Three settings
make the connection: the model URLs, the model names and `AI_API_KEY` (see
[AI endpoints](#ai-endpoints)). To run open models yourself, on your network or on this Mac, see
[Local models](#local-models-optional).

## What it does

| | Feature | What you get |
| --- | --- | --- |
| **Ask and find** | [Ask](docs/HOW_IT_WORKS.md#ask) | Answers grounded in your documents, ending with a `[Sources]` list of the source documents; older versions are marked `(superseded)` |
| | [Search](docs/HOW_IT_WORKS.md#search) | Semantic plus keyword search (70% vectors, 30% BM25), optionally reranked |
| | [Review mode](docs/REVIEW_MODE.md) | Optional, slower, checked answers for decisions and "what is the best way to ..." questions, with a confidence level |
| **Keep it current** | [Version awareness](docs/VERSION_AWARENESS.md) | `Proposal_v1.10` vs `Proposal_v1.12`, and files under `archive` folders, are told from current documents; current ones come first |
| | [Timeline](docs/HOW_IT_WORKS.md#timeline) | What changed since a date, dated by when the documents were modified, not when they were indexed |
| | [Notes](docs/HOW_IT_WORKS.md#notes) | Save decisions and meeting takeaways from your AI tools; indexed immediately |
| **Understand** | [Compare](docs/HOW_IT_WORKS.md#compare) | What two people, teams or projects say about a topic, with cited agreements and disagreements |
| | [Judge](docs/HOW_IT_WORKS.md#judge) | Whether a statement is supported, contradicted or not covered by your documents |
| | [Contradictions](docs/HOW_IT_WORKS.md#contradictions) | Conflicting dates, owners, numbers or decisions between documents, found when a document is added or changes |
| | [Relationships, communities, influence](docs/HOW_IT_WORKS.md#relationships) | Background discovery of how entities relate; clusters; who carries weight on a topic |
| **Trust and measure** | [Guardrails](docs/HOW_IT_WORKS.md#guardrails) | Prompt-injection blocking, source attribution checks, optional PII redaction (off by default) |
| | [Golden questions](docs/EVALUATION.md) | Questions with known answers, checked against your files, scored against the running app |

Everything is available through a web dashboard, an OpenAI-compatible chat endpoint, an MCP server
(23 tools, for Claude Code and other MCP clients), a REST API and a command-line client. Which steps
call your AI service and which run on your computer is in [How each feature works](docs/HOW_IT_WORKS.md).

## How it works

**From folder to index.** Only changed files are processed (by content hash); deleted files are
removed.

```mermaid
flowchart LR
    F["Knowledge folder"] --> S["Sync<br/>new, changed, deleted files"]
    S --> L["Read<br/>PDF, DOCX, PPTX, XLSX,<br/>TXT, MD, HTML, CSV"]
    L --> C["Chunk<br/>with overlap"]
    C --> E["Embed in batches<br/>embedding model"]
    E --> Q[("Qdrant")]
    S --> G["Graph<br/>entities from folders,<br/>modified dates,<br/>supersedes edges"]
    C --> X["Contradiction check<br/>chat model, changed documents only"]
    X --> G
    G --> P[("Parquet graph")]
```

**From question to answer.**

```mermaid
flowchart LR
    U["Your question"] --> IR["Input rails<br/>block prompt injection"]
    IR --> H["Hybrid search<br/>embed, vector top-N,<br/>BM25 blend, rerank"]
    H --> V["Version filter<br/>superseded last"]
    V --> CX["Context<br/>graph summary plus passages,<br/>each with its modified date"]
    CX --> M["Chat model"]
    M --> OR["Output rails<br/>attribution check,<br/>add Sources list"]
    OR --> A["Answer with sources"]
    U -. "review mode, opt in" .-> RV["Draft, three searches,<br/>compare sources, challenge,<br/>verify, revise"]
    RV -.-> A
```

Each passage carries its document's modified date and is shown newest first; the newest version of a
document that exists in several versions is marked `CURRENT VERSION` and shown first. When passages
disagree, the model is told to treat that, or else the most recently modified document, as current and
to name an older figure only as superseded. Notes that quote older figures can still win with a small
model, so spot-check version-sensitive answers ([limits](docs/VERSION_AWARENESS.md#limits)).

## Requirements

| Item | Requirement |
| --- | --- |
| AI service | Any OpenAI-compatible service: your organization's gateway or a server you host (vLLM, Ollama, LM Studio, llama.cpp). It needs a base URL, an API key if it requires one, a chat model, an embedding model (and, optionally, a rerank model). See [AI endpoints](#ai-endpoints). |
| Software | Docker with Compose v2, Python 3 (for the client scripts), `curl` |
| Network | Reach the AI service from your computer (VPN if required). Internet is also needed to pull the container images. |
| Computer | Developed and tested on an Apple Silicon Mac with Docker Desktop. Other platforms are untested. No GPU or large memory needed in this mode. |

## Quick start

```bash
git clone https://github.com/NathanMaine/2nd-brain-for-work-enviroment.git
cd 2nd-brain-for-work-enviroment
cp .env.example .env
```

Edit `.env`: set `KNOWLEDGE_HOST_DIR` to your folder and fill in the AI settings (`LLM_URL`,
`LLM_MODEL`, `EMBED_URL`, `EMBED_MODEL`, `EMBED_DIM`, `QDRANT_COLLECTION`, `AI_API_KEY`;
`.env.example` explains each). Then:

```bash
bash check_env.sh                     # checks Docker and that each AI endpoint accepts your key
docker compose up -d --build
python3 scripts/smoke_test.py --write
```

Open <http://127.0.0.1:8090>. Full instructions: [docs/SETUP.md](docs/SETUP.md).

## Using it

Examples use the default address `http://127.0.0.1:8090`; add `Authorization: Bearer <token>` if you
set `FORGE_API_TOKEN`. Each item links to its full guide.

**Ask.** Use the dashboard, or any OpenAI-compatible chat client pointed at
`http://127.0.0.1:8090/v1`. A document-backed answer ends with a `[Sources]` list, one line per
document, as its path in the knowledge folder. Send `X-NeuralForge-Bypass: true` to talk to the model
without retrieval.

**Versions** ([guide](docs/VERSION_AWARENESS.md)). Name versions the usual way (`Proposal_v1.10.docx`,
`Proposal_v1.12.docx`) or keep old files in an `archive`, `superseded`, `deprecated` or `obsolete`
folder. Search and chat then prefer the current documents and mark older ones `(superseded)`. A question
that names a version ("what did v1.6 say?") still finds it. Nothing to configure; re-sync after adding files.

**Timeline.**

```bash
curl -s "127.0.0.1:8090/api/graph/timeline?since=2026-12-01"                 # by document modified date
curl -s "127.0.0.1:8090/api/graph/timeline?since=2026-12-01&basis=recorded"  # by when it was indexed
```

**Review mode** ([guide](docs/REVIEW_MODE.md)). For decisions, not lookups. It makes up to 7 model calls
and takes minutes.

```bash
curl -s 127.0.0.1:8090/api/review -H 'Content-Type: application/json' \
  -d '{"question": "What is the best way to host the index?"}'
# or on the chat endpoint: add the header  X-NeuralForge-Review: true
```

It is also the **Review a question** panel on the dashboard and the `review_question` MCP tool. With a
reasoning model, set `LLM_SEND_TEMPLATE_KWARGS=true` (and keep `LLM_ENABLE_THINKING=false`) in `.env` if
the server accepts that field, or a review can run out of tokens while thinking; see
[Speed and reasoning models](docs/REVIEW_MODE.md#speed-and-reasoning-models).

**Golden questions** ([guide](docs/EVALUATION.md)). Write a JSON Lines file of questions with the documents
and facts that answer them, check it against your folder, then run it against the app:

```bash
python -m forge.eval.golden verify --set questions.jsonl --knowledge-dir "/path/to/folder"
python -m forge.eval.golden run --set questions.jsonl --mode search      # fast: retrieval only
python -m forge.eval.golden run --set questions.jsonl --mode chat        # answers: old figures, sources
```

Keep a client's question file out of git; it contains the client's real figures.

**Good to know.** Excel sheets are read in full (no row limit) and chunks are embedded and stored in
batches. `node_modules` folders are left out of the index. Redaction is off unless `PII_REDACTION=true`,
so documents, notes and chat are stored and sent as written ([docs/SECURITY.md](docs/SECURITY.md)).
Before deploying a code change, run `python3 scripts/container_test/run.py`
([docs/TESTING.md](docs/TESTING.md#container-test)).

## AI endpoints

Work Brain Trust calls these paths on the URLs you configure, with your key on every request
(`Authorization: Bearer <key>` by default; `AI_AUTH_HEADER` changes the header).

| Role | Setting | Request | Required |
| --- | --- | --- | --- |
| Chat: answers, compare, judge, review, contradiction and relationship analysis | `LLM_URL`, `LLM_MODEL` | `POST /v1/chat/completions` (streaming, and `response_format: json_object`) | Yes |
| Embeddings: indexing and search | `EMBED_URL`, `EMBED_MODEL`, `EMBED_DIM` | `POST /v1/embeddings` | Yes |
| Reranking: ordering search results by relevance | `RERANK_URL`, `RERANK_MODEL` | `POST /v1/rerank` | No (`RERANK_ENABLED=false` skips it) |

The URL is the base without `/v1`. If your service is not OpenAI-compatible (for example a native
Azure OpenAI deployment path), put an OpenAI-compatible gateway in front of it; native paths are not
supported. One API key is used for all three roles; leave it empty for a server that needs none. Your
platform team (or your own server's settings) gives you the URLs, model names and the embedding vector
size (`EMBED_DIM`).

## What gets sent to the AI service

| Data | Sent to |
| --- | --- |
| Text of every indexed passage, as written | Embeddings endpoint, when a document is indexed or changes |
| Your questions and searches | Embeddings endpoint, and chat endpoint for answers |
| Retrieved passages with your question | Chat endpoint (and the rerank endpoint when enabled) |
| Passages from changed documents and from related entities | Chat endpoint, for contradiction and relationship analysis |

Details, including optional redaction: [docs/SECURITY.md](docs/SECURITY.md). Indexing a large folder
produces many embedding and chat calls; see [usage and cost](docs/OPERATIONS.md#api-usage-and-cost).

## Local models (optional)

You do not need a company AI service. Two ways to keep everything on your own hardware:

**A model server on your network (vLLM, Ollama, LM Studio, llama.cpp `llama-server`).** Any server that
speaks the OpenAI API works like a gateway. Set `AI_BACKEND=remote`, point `LLM_URL` and `EMBED_URL`
(and `RERANK_URL`) at it without `/v1` (for example `http://my-server:11434` for Ollama), set `LLM_MODEL`,
`EMBED_MODEL` and `EMBED_DIM` to match, and leave `AI_API_KEY` empty if it needs none. If the server has
no rerank endpoint, set `RERANK_ENABLED=false`. Chat has been run against a vLLM server in a real
deployment (see [review mode](docs/REVIEW_MODE.md)); Ollama and LM Studio expose the same API but have
not been tested here, so run `bash check_env.sh` and `python3 scripts/smoke_test.py` first.

**Models on this Mac.** For an Apple Silicon Mac with 48 GB or more of memory you can run open models
through llama.cpp (Qwen3.6-35B-A3B, Qwen3-Embedding-4B, Qwen3-Reranker-0.6B, about 27 GB of downloads).
Leave `AI_BACKEND` unset and follow [Run the models locally](docs/SETUP.md#appendix-run-the-models-locally).

Either way, nothing leaves your network.

## Documentation

| Document | Contents |
| --- | --- |
| [Setup](docs/SETUP.md) | Connecting to an AI service (your organization's gateway or your own server), first run, connecting clients, uninstalling, local-model appendix |
| [User guide](docs/USER_GUIDE.md) | Organizing the knowledge folder and using every feature |
| [Configuration](docs/CONFIGURATION.md) | Every setting, with defaults |
| [API reference](docs/API_REFERENCE.md) | Every HTTP endpoint |
| [MCP tools](docs/MCP_TOOLS.md) | Every tool available to MCP clients |
| [Ingestion](docs/INGESTION_GUIDE.md) | How documents are read, chunked, updated and removed |
| [Review mode](docs/REVIEW_MODE.md) | The optional multi-step answer: draft, three searches, compare sources, challenge, revise |
| [Golden questions](docs/EVALUATION.md) | Measure retrieval and answers against questions with known answers |
| [Version awareness](docs/VERSION_AWARENESS.md) | How older versions and archived files are told from current ones |
| [How each feature works](docs/HOW_IT_WORKS.md) | How Ask, Search, Compare, Judge, Contradictions, Relationships, Communities, Timeline, Notes and Guardrails are done, and which steps use the AI service |
| [Graph and analysis](docs/GRAPH_ALGORITHMS.md) | Entities, relationships, contradictions, rankings, communities |
| [Guardrails](docs/GUARDRAILS_GUIDE.md) | Input and output safety rails |
| [Architecture](docs/ARCHITECTURE.md) | Components, data flow, storage |
| [Operations](docs/OPERATIONS.md) | Daily running, backups, upgrades, troubleshooting |
| [Security and data handling](docs/SECURITY.md) | What is sent to the AI service, what is stored where, network exposure, limits |
| [Testing](docs/TESTING.md) | Test suite, container test and live smoke test |
| [Design spec](docs/SPEC.md) | Design decisions, model sizing, differences from upstream |
| [Changelog](CHANGELOG.md) | Changes from upstream NeuralForge |
| [Contributing](CONTRIBUTING.md) | Development workflow |

## Project status

- The full test suite passes with the model endpoints and database simulated
  ([docs/TESTING.md](docs/TESTING.md)), including tests for the hosted-API settings, key headers and
  health check. A container test runs the built image against a real Qdrant and a stand-in model server.
- Remote mode was also exercised against a small mock OpenAI-style server that enforces a Bearer key
  (smoke test, `check_env.sh` and the client modules). **It has not been verified against a real
  organization's AI service.** Run `bash check_env.sh` and `python3 scripts/smoke_test.py` against yours
  before relying on it.
- Answer quality depends on the models you connect; spot-check answers against their
  `[Sources]`, and use [golden questions](docs/EVALUATION.md) to measure it on your own documents.

Built on [NeuralForge](https://github.com/NathanMaine/neuralforge) (Apache 2.0; this derivative is
relicensed under MIT), adapted for Apple Silicon and, as its primary mode, for hosted model APIs. The
code package and containers are still named `neuralforge`.

## License

MIT. See [LICENSE](LICENSE).
