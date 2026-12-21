"""Hybrid retrieval: instructed query embedding -> Qdrant -> BM25 fusion -> rerank.

One query embedding per request.  Every consumer (search API, RAG proxy,
MCP tools, compare/judge, contradiction checks) goes through
:func:`hybrid_search` so ranking is consistent everywhere.
"""
import logging
import os
import re
from datetime import datetime, UTC

import forge.config as config
from forge.config import (
    BM25_MAX_KEYWORDS,
    BM25_MIN_KEYWORD_LEN,
    SEARCH_CANDIDATE_MULTIPLIER,
)
from forge.core import embeddings, qdrant_client, reranker, versions

logger = logging.getLogger(__name__)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "just", "because", "but", "and", "or", "if",
    "while", "about", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "it", "its", "i", "me", "my", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "they", "them",
    "their",
}

_BM25_WEIGHT = 0.3


class RetrievalUnavailable(RuntimeError):
    """Search could not run: embeddings or the vector database failed (not 'no results')."""


def extract_keywords(query: str) -> list[str]:
    """Extract BM25-suitable keywords from a query string."""
    words = re.findall(r"\w+", query.lower())
    keywords = [w for w in words if len(w) >= BM25_MIN_KEYWORD_LEN and w not in STOP_WORDS]
    return keywords[:BM25_MAX_KEYWORDS]


def _bm25_fuse(query: str, results: list[dict]) -> list[dict]:
    """Blend min-max normalized vector and BM25 scores (0.7 / 0.3)."""
    keywords = extract_keywords(query)
    if not keywords or len(results) < 2:
        return results
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return results

    tokenized = [str(r.get("text", "")).lower().split() for r in results]
    bm25 = BM25Okapi(tokenized)
    raw = [float(s) for s in bm25.get_scores(keywords)]

    def _norm(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if hi - lo < 1e-12:
            return [0.0 for _ in values]
        return [(v - lo) / (hi - lo) for v in values]

    vec_n = _norm([float(r.get("score", 0.0)) for r in results])
    bm_n = _norm(raw)
    fused = []
    for r, v, b, braw in zip(results, vec_n, bm_n, raw):
        fused.append({
            **r,
            "bm25_score": braw,
            "combined_score": (1 - _BM25_WEIGHT) * v + _BM25_WEIGHT * b,
        })
    fused.sort(key=lambda r: r["combined_score"], reverse=True)
    return fused


def _modified(chunk: dict) -> float | None:
    """The chunk's document modified time as a timestamp, or None when missing or unparseable."""
    try:
        when = datetime.fromisoformat(str(chunk.get("modified_at")))
    except (TypeError, ValueError):
        return None
    return (when if when.tzinfo else when.replace(tzinfo=UTC)).timestamp()


def newest_first(chunks: list[dict]) -> list[dict]:
    """*chunks* with the most recently modified document first, for showing to a model.

    Superseded passages and notes that predate the current version stay last, passages from a
    current version come first, and undated or
    unparseable ones come after dated ones; ties keep
    their relevance order. Which passages are chosen is unchanged, only the order they are shown in,
    so the current document is read first and is the last to be cut by a token budget.
    """
    def key(c: dict):
        when = _modified(c)
        return (_is_stale(c), not c.get("current_version"), float("inf") if when is None else -when)
    return sorted(chunks, key=key)


async def hybrid_search(
    query: str,
    limit: int = 10,
    expert: str | None = None,
    use_rerank: bool = True,
    exclude_document_id: str | None = None,
    candidates: int | None = None,
    vector: list[float] | None = None,
    strict: bool = False,
    per_document: int = 0,
    interactive: bool = False,
) -> list[dict]:
    """Return the top *limit* chunks for *query*; with *per_document*, at most that many from one file.

    *interactive* marks a person waiting for the answer (search, chat). With ``RERANK_BACKEND=judge`` only
    those searches use the larger candidate pool and the judge; background checks keep the plain path.

    Pipeline: query embedding (or a provided *vector*) -> Qdrant top
    ``limit * SEARCH_CANDIDATE_MULTIPLIER`` -> BM25 fusion -> Qwen3
    reranker.  Falls back gracefully at each stage: no reranker keeps the
    fused order; no embedding returns ``[]``, or raises
    :class:`RetrievalUnavailable` when *strict* (so callers can tell an
    outage apart from "nothing found").
    """
    if vector is None:
        vector = await embeddings.get_embedding(query)
    if vector is None:
        logger.warning("hybrid_search: embedding unavailable for query")
        if strict:
            raise RetrievalUnavailable("embedding server unavailable")
        return []

    judged = interactive and use_rerank and config.RERANK_BACKEND == "judge"
    n_candidates = candidates or (config.JUDGE_CANDIDATES if judged
                                  else max(limit * SEARCH_CANDIDATE_MULTIPLIER, 20))
    try:
        results = qdrant_client.search_vectors(vector, limit=n_candidates, expert=expert)
    except qdrant_client.VectorStoreUnavailable as exc:
        if strict:
            raise RetrievalUnavailable(str(exc)) from exc
        return []
    if exclude_document_id:
        results = [r for r in results if r.get("document_id") != exclude_document_id]
    if not results:
        return []

    results = _bm25_fuse(query, results)
    results = _mark_superseded(query, results, limit)
    # Keep every candidate when superseded ones were kept as fill, so a rerank
    # cannot push a current document out in favour of an old one.
    keep = len(results) if any(_is_stale(r) for r in results) else limit
    if judged:
        # with a per-file cap the cap needs the whole judged list to pick from, not just the first *limit*
        results = await _judge_current(query, results, None if per_document else keep)
    elif use_rerank:
        results = await reranker.rerank(query, results, top_k=keep)
        results = sorted(results, key=_is_stale)
    return cap_per_document(results, per_document, limit)


async def _judge_current(query: str, results: list[dict], keep: int | None) -> list[dict]:
    """Judge the first ``JUDGE_MAX_PASSAGES`` current passages; the rest of the current ones follow, then stale ones.

    Old versions are never sent to the judge, so one cannot be promoted over a current document.
    """
    current = [r for r in results if not _is_stale(r)]
    stale = [r for r in results if _is_stale(r)]
    cap = config.JUDGE_MAX_PASSAGES
    judged = await reranker.judge_rerank(query, current[:cap])
    return (judged + current[cap:] + stale)[:keep]  # keep=None: all of it


def cap_per_document(results: list[dict], per_document: int, limit: int) -> list[dict]:
    """The first *limit* results with at most *per_document* from one file (0 = no cap).

    A spreadsheet or a register that matches every row would otherwise fill the whole answer.
    The ``.docx`` and ``.pdf`` of one file count as one. Passages over the cap are not lost when
    there are too few other documents: they fill the remaining places, after the others.
    """
    if per_document <= 0:
        return results[:limit]
    seen: dict[str, int] = {}
    ordered: list[dict] = []
    # Current passages first, then stale ones, whatever the cap does inside each group.
    for group in ([r for r in results if not _is_stale(r)], [r for r in results if _is_stale(r)]):
        kept: list[dict] = []
        over: list[dict] = []
        for r in group:
            family = os.path.splitext(r.get("source", ""))[0].casefold()
            seen[family] = seen.get(family, 0) + 1
            (kept if seen[family] <= per_document else over).append(r)
        ordered += kept + over
    return ordered[:limit]


def _mark_superseded(query: str, results: list[dict], limit: int) -> list[dict]:
    """Flag results from superseded documents; keep them only to fill *limit*.

    Current documents come first.  Superseded ones are dropped when enough
    current ones matched, and otherwise follow them, flagged, so an answer can
    still use them and say they are old.
    """
    for r in results:
        r["superseded"] = versions.is_superseded(r.get("source", ""), query)
        r["current_version"] = versions.is_current_version(r.get("source", ""))
    _mark_predating(query, results)
    current = [r for r in results if not _is_stale(r)]
    if len(current) >= limit:
        return current
    return current + [r for r in results if _is_stale(r)]


def _is_stale(r: dict) -> bool:
    return bool(r.get("superseded") or r.get("predates_current_version"))


def _mark_predating(query: str, results: list[dict]) -> None:
    """Flag unversioned documents last modified before the current version that was retrieved.

    Notes, registers and logs that quote an earlier figure are not versions of anything, so
    nothing else marks them old. A question that names a version asks about history: no flag.
    """
    for r in results:
        r["predates_current_version"] = False
    current = [t for t in (_modified(r) for r in results if r["current_version"]) if t is not None]
    if not current or versions.names_a_version(query):
        return
    reference = max(current)
    for r in results:
        when = _modified(r)
        if (when is not None and when < reference and not r["current_version"] and not r["superseded"]
                and not r.get("source", "").startswith(("http://", "https://"))):
            r["predates_current_version"] = True


def make_search_fn(use_rerank: bool = True, errors: list[str] | None = None):
    """Adapter for the layered context engine's ``search_fn`` signature.

    Pass *errors* to collect outages that would otherwise read as "no results".
    """
    async def _search_fn(query: str, limit: int = 10, expert: str | None = None):
        try:
            return await hybrid_search(query, limit=limit, expert=expert, use_rerank=use_rerank,
                                       strict=errors is not None)
        except RetrievalUnavailable as exc:
            assert errors is not None  # strict is only set when errors was given
            errors.append(str(exc))
            return []
    return _search_fn
