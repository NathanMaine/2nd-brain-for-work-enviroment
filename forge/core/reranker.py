"""Reranker client for a ``/v1/rerank`` endpoint (hosted, or llama-server --rerank).

``POST /v1/rerank`` with ``{model, query, documents}`` returns
``{results: [{index, relevance_score}, ...]}`` (the Cohere-style shape).  Any
failure returns None so callers can fall back to vector/BM25 order.  Set
``RERANK_ENABLED=false`` when the organization's API has no rerank endpoint.
"""
import logging

import httpx

import forge.config as config
from forge.core.utils import ai_headers

logger = logging.getLogger(__name__)


async def rerank_scores(query: str, documents: list[str]) -> list[float] | None:
    """Return one relevance score per document (input order), or None on failure."""
    if not documents:
        return []
    if not query or not config.RERANK_ENABLED:
        return None

    url = f"{config.RERANK_URL}/v1/rerank"
    payload = {"model": config.RERANK_MODEL, "query": query, "documents": documents}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(config.RERANK_TIMEOUT, connect=5.0), headers=ai_headers()) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            results = resp.json().get("results", [])
    except httpx.HTTPStatusError as exc:
        logger.error("Rerank HTTP %s: %s", exc.response.status_code, exc.response.text[:200])
        return None
    except httpx.TimeoutException:
        logger.error("Rerank request timed out: %s", url)
        return None
    except httpx.ConnectError:
        logger.error("Rerank server unreachable: %s", url)
        return None
    except httpx.HTTPError as exc:  # reset, protocol error, bad proxy, ...
        logger.error("Rerank request failed: %s", type(exc).__name__)
        return None
    except ValueError:
        logger.error("Rerank response was not JSON")
        return None

    scores: list[float | None] = [None] * len(documents)
    for item in results:
        idx = item.get("index")
        score = item.get("relevance_score", item.get("score"))
        if isinstance(idx, int) and 0 <= idx < len(documents) and score is not None:
            scores[idx] = float(score)
    if any(s is None for s in scores):
        logger.error("Rerank response missing scores for some documents")
        return None
    return scores  # type: ignore[return-value]


async def rerank(query: str, items: list[dict], text_key: str = "text", top_k: int | None = None) -> list[dict]:
    """Sort *items* by reranker score (stored as ``rerank_score``).

    Returns the input order unchanged (truncated to *top_k*) if reranking
    is disabled or fails.
    """
    if not items:
        return []
    scores = await rerank_scores(query, [str(it.get(text_key, "")) for it in items])
    if scores is None:
        return items[:top_k] if top_k else list(items)
    ranked = []
    for item, score in zip(items, scores):
        ranked.append({**item, "rerank_score": score})
    ranked.sort(key=lambda it: it["rerank_score"], reverse=True)
    return ranked[:top_k] if top_k else ranked
