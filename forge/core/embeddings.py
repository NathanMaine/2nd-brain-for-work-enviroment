"""Embedding client with TTL cache and batch support.

Backend: any OpenAI-compatible ``/v1/embeddings`` endpoint, either an
organization's hosted API or a local llama.cpp ``llama-server --embedding``
serving Qwen3-Embedding.  The vector size must equal ``EMBED_DIM``; unit length is
not required because Qdrant's Cosine metric normalizes vectors on upload.

Some embedding models are asymmetric (Qwen3-Embedding): queries carry an
instruction prefix, documents are embedded as-is.  The prefix comes from
``EMBED_QUERY_INSTRUCTION`` and is skipped when that is empty (the remote
default).  :func:`get_embedding` embeds a *query* by default;
:func:`get_embeddings_batch` embeds *documents* by default.  The cache is
keyed by the exact text sent to the model.
"""
import logging
import time

import httpx

import forge.config as config
from forge.config import EMBED_CACHE_TTL, EMBED_CACHE_MAX
from forge.core.utils import ai_headers

logger = logging.getLogger(__name__)


def format_query(text: str) -> str:
    """Apply the query instruction format (a no-op when the instruction is empty)."""
    instruction = config.EMBED_QUERY_INSTRUCTION
    if not instruction:
        return text
    return f"Instruct: {instruction}\nQuery:{text}"


def _prepare(text: str, kind: str) -> str:
    return format_query(text) if kind == "query" else text


async def infer_embedding(texts: list[str]) -> list[list[float]] | None:
    """Embed *texts* via ``/v1/embeddings`` in batches.

    Returns one vector per input, or None if any batch fails.
    """
    if not texts:
        return []

    url = f"{config.EMBED_URL}/v1/embeddings"
    vectors: list[list[float]] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(config.EMBED_TIMEOUT, connect=5.0), headers=ai_headers()) as client:
            for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
                batch = texts[start : start + config.EMBED_BATCH_SIZE]
                resp = await client.post(url, json={"input": batch, "model": config.EMBED_MODEL})
                resp.raise_for_status()
                data = sorted(resp.json().get("data", []), key=lambda d: d.get("index", 0))
                if len(data) != len(batch):
                    logger.error("Embedding count mismatch: sent %d, got %d", len(batch), len(data))
                    return None
                vectors.extend(item["embedding"] for item in data)
        return vectors
    except httpx.HTTPStatusError as exc:
        logger.error("Embedding HTTP %s: %s", exc.response.status_code, exc.response.text[:200])
        return None
    except httpx.TimeoutException:
        logger.error("Embedding request timed out: %s", url)
        return None
    except httpx.ConnectError:
        logger.error("Embedding server unreachable: %s", url)
        return None
    except httpx.HTTPError as exc:  # reset, protocol error, bad proxy, ...
        logger.error("Embedding request failed: %s", type(exc).__name__)
        return None
    except (KeyError, TypeError, ValueError) as exc:
        logger.error("Malformed embedding response: %s", exc)
        return None

# Cache: text -> (embedding_vector, timestamp)
_cache: dict[str, tuple[list[float], float]] = {}


def _is_valid(entry: tuple[list[float], float]) -> bool:
    """Return True if the cache entry has not expired."""
    return (time.monotonic() - entry[1]) < EMBED_CACHE_TTL


def _evict_expired() -> None:
    """Remove all expired entries from the cache."""
    now = time.monotonic()
    expired = [k for k, (_, ts) in _cache.items() if (now - ts) >= EMBED_CACHE_TTL]
    for k in expired:
        del _cache[k]


def _evict_oldest(need_space: int = 1) -> None:
    """Evict the oldest entries to make room for *need_space* new items.

    First removes expired entries.  If still over capacity, drops the
    oldest entries by timestamp.
    """
    _evict_expired()
    overflow = len(_cache) + need_space - EMBED_CACHE_MAX
    if overflow <= 0:
        return
    # Sort by timestamp ascending (oldest first), evict overflow count
    by_age = sorted(_cache.items(), key=lambda kv: kv[1][1])
    for key, _ in by_age[:overflow]:
        del _cache[key]


async def get_embedding(text: str, kind: str = "query") -> list[float] | None:
    """Return the embedding for *text*, serving from cache when possible.

    *kind* is ``"query"`` (instruction-prefixed, the default) or
    ``"document"``.  Returns *None* if the embedding server fails.
    """
    text = _prepare(text, kind)
    cached = _cache.get(text)
    if cached is not None and _is_valid(cached):
        return cached[0]

    result = await infer_embedding([text])
    if result is None or len(result) == 0:
        return None

    vec = result[0]
    _evict_oldest(need_space=1)
    _cache[text] = (vec, time.monotonic())
    return vec


async def get_embeddings_batch(
    texts: list[str], kind: str = "document"
) -> list[list[float] | None]:
    """Batch embed a list of texts (documents by default).

    Texts with valid cache entries are returned immediately.  Cache
    misses are collected and sent to the embedding server in batches.
    The results are merged back in the original order.

    Returns a list with one entry per input text.  Individual entries
    are *None* if the embedding could not be obtained.
    """
    if not texts:
        return []

    texts = [_prepare(t, kind) for t in texts]
    results: list[list[float] | None] = [None] * len(texts)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    # Phase 1: check cache
    for i, text in enumerate(texts):
        cached = _cache.get(text)
        if cached is not None and _is_valid(cached):
            results[i] = cached[0]
        else:
            miss_indices.append(i)
            miss_texts.append(text)

    if not miss_texts:
        return results

    # Phase 2: batch call the embedding server for all misses
    embeddings = await infer_embedding(miss_texts)

    if embeddings is None:
        logger.warning("Batch embedding failed for %d texts", len(miss_texts))
        return results

    # Phase 3: merge results and update cache
    _evict_oldest(need_space=len(embeddings))
    now = time.monotonic()

    for idx, vec in zip(miss_indices, embeddings):
        results[idx] = vec
        _cache[texts[idx]] = (vec, now)

    return results


def clear_cache() -> None:
    """Remove all entries from the embedding cache."""
    _cache.clear()


def get_cache_stats() -> dict:
    """Return cache statistics.

    Keys:
        size: current number of entries
        max_size: configured maximum
        ttl_seconds: configured TTL
        valid: number of entries that have not expired
        expired: number of entries past TTL but not yet evicted
    """
    now = time.monotonic()
    valid = sum(1 for _, (__, ts) in _cache.items() if (now - ts) < EMBED_CACHE_TTL)
    return {
        "size": len(_cache),
        "max_size": EMBED_CACHE_MAX,
        "ttl_seconds": EMBED_CACHE_TTL,
        "valid": valid,
        "expired": len(_cache) - valid,
    }
