"""Central configuration for Work Brain Trust.

The primary deployment connects to an organization's own hosted AI endpoints
(``AI_BACKEND=remote``): chat, embeddings and optionally reranking are
OpenAI-style HTTP APIs reached with an API key, so no model compute runs on
the local machine.  ``AI_BACKEND=local`` (the code default) instead targets
llama.cpp ``llama-server`` processes on the Mac host, which the API container
reaches through ``host.docker.internal``.
"""
import logging
import os


def _bool(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


# Which kind of model endpoints are configured: "remote" (hosted, API key) or
# "local" (llama-server on this machine).  Only the defaults below differ.
AI_BACKEND = os.environ.get("AI_BACKEND", "local").strip().lower()
if AI_BACKEND not in ("local", "remote"):
    raise ValueError(f"AI_BACKEND must be 'local' or 'remote', got {AI_BACKEND!r}")
_REMOTE = AI_BACKEND == "remote"

# Credentials for the model endpoints (one key shared by chat, embeddings, rerank).
# Sent as "Authorization: Bearer <key>"; set AI_AUTH_HEADER (for example "api-key")
# to send the raw key in a different header instead.
AI_API_KEY = os.environ.get("AI_API_KEY", "")
AI_AUTH_HEADER = os.environ.get("AI_AUTH_HEADER", "Authorization")
# Path appended to each model URL for the /health check.
AI_HEALTH_PATH = os.environ.get("AI_HEALTH_PATH", "/v1/models" if _REMOTE else "/health")

# LLM (OpenAI-compatible chat; default model is Qwen3.6-35B-A3B on llama-server)
LLM_URL = os.environ.get("LLM_URL", "http://host.docker.internal:8080")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.6-35b-a3b")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "180"))

# Review mode (see docs/REVIEW_MODE.md): hard limits on one review.
REVIEW_MAX_CALLS = int(os.environ.get("REVIEW_MAX_CALLS", "7"))
REVIEW_TIMEOUT = float(os.environ.get("REVIEW_TIMEOUT", "900"))
REVIEW_MAX_TOKENS = int(os.environ.get("REVIEW_MAX_TOKENS", "6000"))
REVIEW_MAX_PASSAGES = int(os.environ.get("REVIEW_MAX_PASSAGES", "24"))
REVIEW_PASSAGE_CHARS = int(os.environ.get("REVIEW_PASSAGE_CHARS", "900"))
REVIEW_MAX_GROUPS = int(os.environ.get("REVIEW_MAX_GROUPS", "6"))
LLM_ENABLE_THINKING = _bool("LLM_ENABLE_THINKING", "false")
# chat_template_kwargs is a llama.cpp extension; hosted APIs may reject it.
LLM_SEND_TEMPLATE_KWARGS = _bool("LLM_SEND_TEMPLATE_KWARGS", "false" if _REMOTE else "true")

# Embeddings (OpenAI-compatible /v1/embeddings; default Qwen3-Embedding on llama-server)
EMBED_URL = os.environ.get("EMBED_URL", "http://host.docker.internal:8081")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding-4b")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "2560"))
# Query instruction prefix is specific to Qwen3-Embedding; empty disables it.
EMBED_QUERY_INSTRUCTION = os.environ.get(
    "EMBED_QUERY_INSTRUCTION",
    "" if _REMOTE else (
        "Given a question about work projects, people, systems or decisions, "
        "retrieve passages that answer it"
    ),
)
EMBED_CACHE_TTL = int(os.environ.get("EMBED_CACHE_TTL", "300"))
EMBED_CACHE_MAX = int(os.environ.get("EMBED_CACHE_MAX", "500"))
EMBED_BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "16"))
EMBED_TIMEOUT = float(os.environ.get("EMBED_TIMEOUT", "120"))

# Reranker (OpenAI/Cohere-style /v1/rerank; default Qwen3-Reranker on llama-server --rerank)
RERANK_URL = os.environ.get("RERANK_URL", "http://host.docker.internal:8082")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "qwen3-reranker-0.6b")
RERANK_ENABLED = _bool("RERANK_ENABLED", "true")
RERANK_TIMEOUT = float(os.environ.get("RERANK_TIMEOUT", "60"))

# Qdrant
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "neuralforge")

# Graph (networkx, persisted as Parquet)
GRAPH_DATA_DIR = os.environ.get("GRAPH_DATA_DIR", "data/graph")

# Guardrails (local rails, no NeMo)
GUARDRAILS_ENABLED = _bool("GUARDRAILS_ENABLED", "true")
GUARDRAILS_JUDGE = _bool("GUARDRAILS_JUDGE", "false")

# Data
DATA_DIR = os.environ.get("DATA_DIR", "data")
LOG_DIR = os.environ.get("LOG_DIR", "data/logs")

# Knowledge folder (OneDrive / SharePoint synced, mounted read-only)
KNOWLEDGE_DIR = os.environ.get("KNOWLEDGE_DIR", "/data/knowledge")
KNOWLEDGE_SYNC_MINUTES = int(os.environ.get("KNOWLEDGE_SYNC_MINUTES", "15"))
KNOWLEDGE_MANIFEST = os.environ.get("KNOWLEDGE_MANIFEST", "data/knowledge_manifest.json")
CONTRADICTION_CHECK_ON_INGEST = _bool("CONTRADICTION_CHECK_ON_INGEST", "true")
CONTRADICTION_CHECK_BACKGROUND = _bool("CONTRADICTION_CHECK_BACKGROUND", "true")
CONTRADICTION_NEIGHBORS = int(os.environ.get("CONTRADICTION_NEIGHBORS", "4"))

# Server (listen address/port are fixed in the Dockerfile: 0.0.0.0:8090,
# published on 127.0.0.1 only by docker-compose.yml)
FORGE_API_TOKEN = os.environ.get("FORGE_API_TOKEN", "")

# Chat: how many retrieved passages the model is shown, and the most that may come from one file
# (0 = no cap). More passages find more detail but make the prompt longer.
def _int_at_least(name: str, default: str, minimum: int) -> int:
    raw = os.environ.get(name, default)
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


CHAT_PASSAGES = _int_at_least("CHAT_PASSAGES", "12", 1)
CHAT_MAX_PER_DOCUMENT = _int_at_least("CHAT_MAX_PER_DOCUMENT", "0", 0)

# Conflict check: how many of a document's passages (from the start) are compared with other documents.
# A larger value reaches conflicts late in long files; model calls per document stay capped at 12 pairs.
CONTRADICTION_MAX_CHUNKS = _int_at_least("CONTRADICTION_MAX_CHUNKS", "8", 1)

# Judge reranker (see docs/CONFIGURATION.md): the chat model rates each current passage 0 to 9 for how well it
# answers the question. Used by search and chat only, and only when RERANK_BACKEND=judge.
RERANK_BACKEND = os.environ.get("RERANK_BACKEND", "cross-encoder").strip().lower()
if RERANK_BACKEND not in ("cross-encoder", "judge"):
    raise ValueError(f"RERANK_BACKEND must be 'cross-encoder' or 'judge', got {RERANK_BACKEND!r}")
JUDGE_CANDIDATES = _int_at_least("JUDGE_CANDIDATES", "100", 20)
JUDGE_MAX_PASSAGES = _int_at_least("JUDGE_MAX_PASSAGES", "30", 1)
JUDGE_CONCURRENCY = _int_at_least("JUDGE_CONCURRENCY", "8", 1)
_JUDGE_DEADLINE_RAW = os.environ.get("JUDGE_DEADLINE", "25")
try:
    JUDGE_DEADLINE = float(_JUDGE_DEADLINE_RAW)
except ValueError:
    raise ValueError(f"JUDGE_DEADLINE must be a number of seconds, got {_JUDGE_DEADLINE_RAW!r}") from None
if JUDGE_DEADLINE <= 0:
    raise ValueError(f"JUDGE_DEADLINE must be above 0 seconds, got {JUDGE_DEADLINE}")

# Search
SEARCH_DEFAULT_LIMIT = 10
SEARCH_CANDIDATE_MULTIPLIER = 3
BM25_MAX_KEYWORDS = 5
BM25_MIN_KEYWORD_LEN = 4

# Chunking
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))

# Host names the API answers to (protects against DNS rebinding and cross-site
# requests). host.docker.internal lets other local containers reach it.
EXTRA_HOSTS = {
    h.strip().lower() for h in os.environ.get("FORGE_ALLOWED_HOSTS", "").split(",") if h.strip()
}
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"} | EXTRA_HOSTS

# Personal data. Off: documents, notes, uploads and chat are stored and sent to
# the AI service as written. On: SSNs, emails, phone, card and IP numbers are
# replaced with [REDACTED].
PII_REDACTION = _bool("PII_REDACTION", "false")


def warn_retired_settings() -> None:
    """Say so when a setting that no longer does anything is still set."""
    if os.environ.get("KNOWLEDGE_SCRUB_PII"):
        logging.getLogger(__name__).warning(
            "KNOWLEDGE_SCRUB_PII is no longer used. Redaction is off unless PII_REDACTION=true.")
    if os.environ.get("SCRAPE_ENABLED"):
        logging.getLogger(__name__).warning(
            "SCRAPE_ENABLED is no longer used. The blog scraper was removed.")

# Discovery
DISCOVERY_INTERVAL_HOURS = int(os.environ.get("DISCOVERY_INTERVAL_HOURS", "6"))
DISCOVERY_PAIRS_PER_RUN = int(os.environ.get("DISCOVERY_PAIRS_PER_RUN", "20"))
DISCOVERY_CONFIDENCE_FLOOR = float(os.environ.get("DISCOVERY_CONFIDENCE_FLOOR", "0.6"))

# File types with a text loader (see forge.ingest.document_loader.LOADERS)
SUPPORTED_FILE_TYPES = {
    ".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx", ".html", ".csv",
}
