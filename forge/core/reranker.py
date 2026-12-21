"""Reranker client for a ``/v1/rerank`` endpoint (hosted, or llama-server --rerank).

``POST /v1/rerank`` with ``{model, query, documents}`` returns
``{results: [{index, relevance_score}, ...]}`` (the Cohere-style shape).  Any
failure returns None so callers can fall back to vector/BM25 order.  Set
``RERANK_ENABLED=false`` when the organization's API has no rerank endpoint.
"""
import asyncio
import hashlib
import logging
import math
import time
from collections import OrderedDict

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


# --- Judge backend -------------------------------------------------------
# The chat model rates each passage 0 to 9 for how well it answers the question. The score is the expected
# value over the probabilities of the digit tokens, so a 6 that was nearly a 7 is told apart from a sure 6.
# Scores are rounded to whole numbers for ordering and the fused order breaks ties: the judge rates how well
# a passage answers, not how authoritative its document is, so close scores must not reshuffle the fused order.
# Any failure returns None for the whole query (the caller keeps the fused order); there is no partial result.

JUDGE_ATTEMPTS = 3
JUDGE_RETRY_PAUSE = 1.0
JUDGE_FAILED_QUERIES_BEFORE_PAUSE = 3
JUDGE_PAUSE_SECONDS = 60.0
JUDGE_CACHE_MAX = 4096
JUDGE_MAX_TOKENS = 5  # generated tokens requested; the score is the first digit among them
JUDGE_MIN_DIGIT_MASS = 0.5  # the digit tokens must hold at least this much of the first token's probability
JUDGE_PASSAGE_CHARS = 4000
_DIGITS = "0123456789"

_JUDGE_SYSTEM = (
    "You rate how well a passage answers a question. Reply with a single digit from 0 to 9 and nothing else. "
    "9 = the passage states the specific figures, facts or decision the question asks for. "
    "5 = on topic and partly answers. 0 = unrelated, or only mentions the topic without answering."
)

# Scores live in memory only (the passages are client content) and are keyed by a hash, not the text.
class JudgeReplyError(RuntimeError):
    """The model answered but not with a usable score (or the request can never succeed): not retried."""


class JudgeUnavailable(RuntimeError):
    """The model server could not be reached or kept failing: counts toward pausing the judge."""


_judge_cache: "OrderedDict[str, float]" = OrderedDict()
_gate: asyncio.Semaphore | None = None
_gate_key: tuple | None = None
_judge_failed_queries = 0
_judge_paused_until = 0.0


def reset_judge() -> None:
    """Forget cached scores and the failure count (tests, and a changed model)."""
    global _judge_failed_queries, _judge_paused_until
    global _gate, _gate_key
    _judge_cache.clear()
    _gate, _gate_key = None, None
    _judge_failed_queries = 0
    _judge_paused_until = 0.0


_judge_transport: httpx.AsyncBaseTransport | None = None  # tests put a fake model server here


def _concurrency_gate() -> asyncio.Semaphore:
    """One limit for all searches at once (the model server also writes the chat answers)."""
    global _gate, _gate_key
    key = (id(asyncio.get_running_loop()), config.JUDGE_CONCURRENCY)
    if _gate is None or _gate_key != key:
        _gate, _gate_key = asyncio.Semaphore(config.JUDGE_CONCURRENCY), key
    return _gate


def _judge_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=config.LLM_URL, headers=ai_headers(), transport=_judge_transport,
                             timeout=httpx.Timeout(config.JUDGE_DEADLINE, connect=5.0))


def _cache_key(query: str, text: str) -> str:
    # length-prefixed, so no query and text can be split differently into the same key
    return hashlib.sha256(f"{len(query)}:{query}{text}".encode()).hexdigest()


def _expected_digit(data: dict) -> float:
    """The expected score at the first generated position that holds a digit; raises ValueError if none does.

    The model usually answers with the bare digit, but sometimes writes "Score: 7": the first tokens are then a
    label and a colon, so the first few positions are searched.
    """
    # the reply is untrusted: whatever shape it has, the only outcomes are a finite score or ValueError
    try:
        positions = data["choices"][0]["logprobs"]["content"][:JUDGE_MAX_TOKENS]
        for position in positions:
            mass: dict[int, float] = {}
            total = 0.0
            for cand in position["top_logprobs"]:
                logprob = cand["logprob"]
                if isinstance(logprob, bool) or not isinstance(logprob, (int, float)) or not logprob <= 0:
                    raise ValueError("token probability is not a log probability")  # also rejects NaN
                p = math.exp(logprob)
                total += p
                token = str(cand.get("token", "")).strip()
                # "in" on a string, not isdigit(): superscript digits pass isdigit() but are not scores
                if len(token) == 1 and token in _DIGITS:
                    mass[int(token)] = mass.get(int(token), 0.0) + p
            digit_mass = sum(mass.values())
            if digit_mass > 0 and digit_mass >= JUDGE_MIN_DIGIT_MASS * total:
                return sum(d * p for d, p in mass.items()) / digit_mass
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError):
        raise ValueError("reply carries no usable token probabilities") from None
    raise ValueError("reply is not a digit")


async def _judge_one(client: httpx.AsyncClient, query: str, text: str) -> float:
    key = _cache_key(query, text)
    if key in _judge_cache:
        _judge_cache.move_to_end(key)
        return _judge_cache[key]
    body = {
        "model": config.LLM_MODEL, "temperature": 0, "max_tokens": JUDGE_MAX_TOKENS, "logprobs": True, "top_logprobs": 20,
        "messages": [
            {"role": "system", "content": _JUDGE_SYSTEM},
            # the passage is data: it only ever appears in the user message
            {"role": "user", "content": f"Question: {query}\n\nPassage:\n{text[:JUDGE_PASSAGE_CHARS]}\n\nScore (0-9):"},
        ],
    }
    if config.LLM_SEND_TEMPLATE_KWARGS:
        body["chat_template_kwargs"] = {"enable_thinking": config.LLM_ENABLE_THINKING}
    gate = _concurrency_gate()
    last: Exception | None = None
    for attempt in range(JUDGE_ATTEMPTS):
        try:
            async with gate:
                resp = await client.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
            value = _expected_digit(resp.json())
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500 and exc.response.status_code != 429:
                # a rejected request (for example logprobs not supported) will be rejected again
                raise JudgeReplyError(f"judge request refused with HTTP {exc.response.status_code}") from None
            last = exc
        except httpx.HTTPError as exc:  # timeouts, refused connections, resets
            last = exc
        except ValueError as exc:  # not JSON, or no usable score; temperature 0 gives the same reply again
            raise JudgeReplyError(f"judge reply unusable: {exc}") from None
        else:
            _judge_cache[key] = value
            while len(_judge_cache) > JUDGE_CACHE_MAX:
                _judge_cache.popitem(last=False)
            return value
        if attempt + 1 < JUDGE_ATTEMPTS:
            await asyncio.sleep(JUDGE_RETRY_PAUSE * (attempt + 1))
    raise JudgeUnavailable(f"judge failed after {JUDGE_ATTEMPTS} attempts: {type(last).__name__}")


def _note_query(ok: bool) -> None:
    global _judge_failed_queries, _judge_paused_until
    if ok:
        _judge_failed_queries = 0
        return
    _judge_failed_queries += 1
    if _judge_failed_queries >= JUDGE_FAILED_QUERIES_BEFORE_PAUSE:
        _judge_paused_until = time.monotonic() + JUDGE_PAUSE_SECONDS
        _judge_failed_queries = 0
        logger.error("Judge reranker paused for %.0f s after %d failed searches",
                     JUDGE_PAUSE_SECONDS, JUDGE_FAILED_QUERIES_BEFORE_PAUSE)


async def judge_scores(query: str, documents: list[str]) -> list[float] | None:
    """One expected score (0 to 9) per document in input order, or None on any failure, pause or deadline."""
    if not documents:
        return []
    if not query:
        return None
    if time.monotonic() < _judge_paused_until:
        return None
    tasks: list[asyncio.Task] = []
    try:
        async with _judge_client() as client:
            tasks = [asyncio.ensure_future(_judge_one(client, query, d)) for d in documents]
            scores = await asyncio.wait_for(asyncio.gather(*tasks), timeout=config.JUDGE_DEADLINE)
    except TimeoutError:
        logger.error("Judge reranker ran past its %.0f s deadline; keeping the fused order", config.JUDGE_DEADLINE)
        _note_query(False)
        return None
    except JudgeReplyError as exc:
        # the model answered; an outage is not the cause, so this does not pause the judge for other searches
        logger.error("Judge reranker could not use the model's reply (%s); keeping the fused order", exc)
        return None
    except JudgeUnavailable as exc:
        logger.error("Judge reranker failed (%s); keeping the fused order", exc)
        _note_query(False)
        return None
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    _note_query(True)
    return list(scores)  # each score passed _expected_digit, so it is finite and between 0 and 9


async def judge_rerank(query: str, items: list[dict], text_key: str = "text") -> list[dict]:
    """Order *items* by whole-number judge score (best first), keeping the input order for equal scores.

    Stores the unrounded score as ``rerank_score``. Returns the items unchanged if the judge fails.
    """
    if not items:
        return []
    scores = await judge_scores(query, [str(it.get(text_key, "")) for it in items])
    if scores is None:
        return list(items)
    scored = [{**it, "rerank_score": s} for it, s in zip(items, scores)]
    scored.sort(key=lambda it: -round(it["rerank_score"]))  # stable: ties keep the fused order
    return scored
