# Setup

Installs Work Brain Trust on one computer and connects it to your organization's AI service.
Takes about 15 minutes once you have the API details. To run open models locally instead, use
the [appendix](#appendix-run-the-models-locally).

## 1. Prerequisites

| Requirement | Check | Install |
| --- | --- | --- |
| AI service details (see below) | ask your AI platform team | |
| Docker Desktop with Compose v2 | `docker compose version` | <https://www.docker.com/products/docker-desktop/> (a paid subscription may apply in larger organizations) |
| Python 3.9+ | `python3 --version` | ships with the Xcode command line tools |
| `curl` | `curl --version` | preinstalled on macOS |
| Network path to the AI service | `curl -I <your LLM_URL>` | connect the VPN if one is required |

Developed and tested on an Apple Silicon Mac. No GPU or large memory is needed in this mode,
because the models run on your organization's servers.

**Details to collect from your AI platform team:**

| You need | Setting |
| --- | --- |
| Base URL of the chat API (no `/v1`) | `LLM_URL` |
| Chat model name | `LLM_MODEL` |
| Base URL of the embeddings API | `EMBED_URL` |
| Embedding model name | `EMBED_MODEL` |
| Embedding vector size (dimensions) | `EMBED_DIM` |
| API key | `AI_API_KEY` |
| Whether a rerank API exists (`POST /v1/rerank`), its URL and model name | `RERANK_URL`, `RERANK_MODEL` |
| The header the key goes in, if not `Authorization: Bearer` | `AI_AUTH_HEADER` |

The service must be OpenAI-compatible: `POST /v1/chat/completions` (with streaming and
`response_format: json_object`), `POST /v1/embeddings`, and optionally `POST /v1/rerank`.
Work Brain Trust appends these paths to the URLs, so they cannot be changed. If your service
uses other paths, put an OpenAI-compatible gateway in front of it.

Confirm with your security team that sending your documents to that service is allowed
([what is sent](SECURITY.md#what-is-sent-to-the-ai-service)).

## 2. Get the code

```bash
git clone https://github.com/NathanMaine/2nd-brain-for-work-enviroment.git
cd 2nd-brain-for-work-enviroment
```

## 3. Choose the knowledge folder

This is the folder the system indexes. It is mounted read-only; the system never changes it.

1. Create or pick a folder, for example `~/Knowledge`, or a OneDrive-synced library such as
   `~/Library/CloudStorage/OneDrive-<Company>/Knowledge`.
2. For OneDrive or SharePoint: in Finder, right-click the folder and choose
   **Always Keep on This Device**. Online-only placeholder files are skipped.
3. Organize it as described in the [user guide](USER_GUIDE.md#1-organize-the-knowledge-folder).
   The top-level folder names (`projects/`, `people/`, `teams/`...) decide how documents are
   grouped.

## 4. Configure

```bash
cp .env.example .env
```

Edit `.env`. The file is git-ignored; it holds your API key, so do not commit or share it.

```bash
KNOWLEDGE_HOST_DIR=/Users/<you>/Library/CloudStorage/OneDrive-<Company>/Knowledge

AI_BACKEND=remote
LLM_URL=https://<your-ai-host>
LLM_MODEL=<chat model name>
EMBED_URL=https://<your-ai-host>
EMBED_MODEL=<embedding model name>
EMBED_DIM=<vector size, for example 1536>
QDRANT_COLLECTION=brain_<embedding-model>
AI_API_KEY=<your key>
RERANK_ENABLED=false           # set true, and RERANK_URL / RERANK_MODEL, if your API has /v1/rerank
```

Set `EMBED_DIM` to the size your embedding model produces and give `QDRANT_COLLECTION` a name
of your own. The vector collection is fixed to one dimension; the defaults (2560, `neuralforge`)
belong to a local model. If the dimension does not match, `/health` reports
`qdrant_collection_dimension`. Every setting is in [CONFIGURATION.md](CONFIGURATION.md).

## 5. Check the connection

```bash
bash check_env.sh
```

`check_env.sh` reads `.env` and, for each model URL, requests `AI_HEALTH_PATH` (default
`/v1/models`) with your key. It reports:

| Result | Meaning |
| --- | --- |
| `answered 200` | The URL and key work |
| `HTTP 401` / `403` | The key was rejected: check `AI_API_KEY` and `AI_AUTH_HEADER` |
| `HTTP 404` | That path does not exist on your API: set `AI_HEALTH_PATH` to one it serves, or check the URL (base URL only, no `/v1`) |
| `no response` | Network, VPN or the URL |
| `embedding size: model returns N dimensions, matches EMBED_DIM` | The embeddings API works and `EMBED_DIM` is right |
| `embedding size: ... EMBED_DIM=` mismatch | Set `EMBED_DIM` to the size it reports and use a new `QDRANT_COLLECTION` |

Fix every FAIL before continuing. The health path is only a reachability probe; the embedding
size check makes one real embeddings call, and the smoke test in step 7 checks real chat,
embedding and rerank calls. `.env` values may carry inline comments (`EMBED_DIM=1536  # note`),
which `check_env.sh`, the smoke test and Docker Compose all read the same way.

## 6. Start the application

```bash
docker compose up -d --build
docker compose ps              # neuralforge-api and neuralforge-qdrant: running
curl -s 127.0.0.1:8090/health
```

`/health` reports `"status": "healthy"` when the database and every enabled model endpoint
answer. Otherwise it reports `"degraded"` and lists the problems.

The first folder sync starts 20 seconds after the API starts and then repeats every 15
minutes. **First indexing sends every document to your AI service**; read
[API usage and cost](OPERATIONS.md#api-usage-and-cost) before pointing it at a large folder.

## 7. Verify with the smoke test

```bash
python3 scripts/smoke_test.py --write
```

With `AI_BACKEND=remote` it reads `.env`, calls your endpoints with your key and checks the
embedding size, a chat reply in JSON, rerank ordering (if enabled) and the API's own health.
Every line must say PASS. The checks are listed in [TESTING.md](TESTING.md#live-smoke-test).
`--write` stores one test note under the entity `nf-smoke-test`
([how to remove it](OPERATIONS.md#remove-a-note-or-entity)). Omit it for a read-only check.

## 8. Connect your tools

**Web dashboard:** <http://127.0.0.1:8090>

**Claude Code (MCP):**

```bash
claude mcp add --transport http neuralforge http://127.0.0.1:8090/mcp
```

If `FORGE_API_TOKEN` is set, add `--header "Authorization: Bearer <token>"`.

**OpenAI-compatible chat clients** (Open WebUI, Continue, scripts):

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8090/v1` |
| Model | the value of `LLM_MODEL` |
| API key | the value of `FORGE_API_TOKEN`, or any placeholder if unset |

**Command line:** `python3 examples/kb.py --help`

## 9. After a reboot

Docker Desktop restarts the containers. There is nothing else to start.

## 10. Stop or uninstall

| Goal | Command |
| --- | --- |
| Stop, keep all data | `docker compose down` |
| Delete indexed data (vectors, graph, notes) | `docker compose down -v` |
| Remove the code | delete the cloned folder (it contains `.env` with your key) |

`docker compose down -v` deletes the notes you added through the API or MCP. Back them up
first ([OPERATIONS.md](OPERATIONS.md#backups)).

---

## Appendix: run the models locally

Use this instead of steps 1, 4 and 5 when you cannot or do not want to use a hosted API. It
needs an Apple Silicon Mac with 48 GB or more of memory and about 35 GB of free disk. Nothing
leaves the computer.

| Requirement | Check | Install |
| --- | --- | --- |
| Apple Silicon Mac, 48 GB+ memory | `sysctl -n hw.memsize` (bytes) | not negotiable: the 22 GB model needs this |
| 35 GB free disk | `df -h ~` | free space |
| Homebrew | `brew --version` | <https://brew.sh> |
| llama.cpp | `llama-server --version` | `brew install llama.cpp` |
| Hugging Face CLI | `hf --version` | `pip3 install -U "huggingface_hub[cli]"` |

1. `cp .env.example .env`, delete or comment out `AI_BACKEND=remote`, and set
   `KNOWLEDGE_HOST_DIR`. All other settings default to the local servers.
2. `bash check_env.sh` reports PASS, WARN or FAIL for hardware, tools, model files, ports and
   the knowledge folder. WARN lines about missing model files are expected before the download.
3. Download and start the models:

   ```bash
   scripts/models.sh download     # ~27 GB into ~/.neuralforge/models, one time
   scripts/models.sh start        # starts 3 servers; the LLM takes about a minute to load
   scripts/models.sh status       # all three should say "healthy"
   ```

   | Server | Port | Model |
   | --- | --- | --- |
   | `llm` | 8080 | Qwen3.6-35B-A3B |
   | `embed` | 8081 | Qwen3-Embedding-4B |
   | `rerank` | 8082 | Qwen3-Reranker-0.6B |

   The servers listen on `127.0.0.1` only. Logs: `~/.neuralforge/logs/<name>.log`.
4. Continue with steps 6 to 8 above. The chat-client model name is `qwen3.6-35b-a3b`.
5. After a reboot, start the model servers again: `scripts/models.sh start`.
6. To stop everything: `docker compose down && scripts/models.sh stop`. To delete the
   models: `rm -rf ~/.neuralforge`.
