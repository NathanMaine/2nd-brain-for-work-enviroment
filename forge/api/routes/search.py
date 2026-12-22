"""Search API route: hybrid retrieval (vector + BM25 + rerank) with layered context."""
import asyncio
import logging

from fastapi import APIRouter, HTTPException, Query

from forge.config import SEARCH_DEFAULT_LIMIT

router = APIRouter(prefix="/api", tags=["search"])
logger = logging.getLogger(__name__)


def _extract_keywords(query: str) -> list[str]:
    """Extract BM25-suitable keywords from a query string."""
    from forge.core.retrieval import extract_keywords
    return extract_keywords(query)


@router.get("/search")
async def search(
    q: str = Query(..., min_length=1, description="Search query"),
    limit: int = Query(SEARCH_DEFAULT_LIMIT, ge=1, le=100),
    expert: str | None = Query(None, description="Filter by expert name"),
    max_tokens: int = Query(4000, ge=100, le=32000),
    layers: int = Query(3, ge=0, le=3, description="Max layer depth (0-3)"),
    compress: bool = Query(False, description="Apply AAAK compression to layer 2 (rewrites text)"),
):
    """Search the knowledge base.

    Returns reranked results plus an assembled layered context suitable
    for LLM consumption.
    """
    from forge.api.main import get_graph_engine
    from forge.core.retrieval import RetrievalUnavailable, hybrid_search
    from forge.layers.engine import get_context

    engine = get_graph_engine()

    # One hybrid retrieval (embed once, vector + BM25 + rerank); the layers
    # slice this ranked list instead of re-querying.  With layer 3 on, the
    # top chunks go to layer 3 and the next ones to layer 2,
    # so no chunk appears twice.
    deep_n = 5 if layers >= 3 else 0
    error = None
    try:
        ranked = await hybrid_search(q, limit=max(limit, 10) + deep_n, expert=expert, strict=True,
                                     interactive=True)
    except RetrievalUnavailable as exc:
        ranked, error = [], str(exc)

    async def _search_fn(query: str, limit: int = 10, expert: str | None = None):
        return ranked[deep_n : deep_n + limit]

    async def _deep_search_fn(query: str, limit: int = 5, expert: str | None = None):
        return ranked[: min(limit, deep_n)]

    ctx = await get_context(
        query=q,
        max_tokens=max_tokens,
        max_layer=layers,
        expert_filter=expert,
        compress_chunks=compress,
        graph_engine=engine,
        search_fn=_search_fn,
        deep_search_fn=_deep_search_fn,
    )

    response = {
        "query": q,
        "keywords": _extract_keywords(q),
        "results": ranked[:limit],
        "context": {
            "layer_0": ctx.layer_0,
            "layer_1": ctx.layer_1,
            "layer_2": ctx.layer_2,
            "layer_3": ctx.layer_3,
            "total_tokens": ctx.total_tokens,
            "layers_used": ctx.layers_used,
            "experts_referenced": ctx.experts_referenced,
            "assembled": ctx.as_text(),
        },
    }
    if error:
        response["error"] = error
    return response


@router.get("/document")
async def document(document_id: str = Query(..., min_length=1, max_length=200, description="`document_id` of a search result")):
    """Every stored chunk of one document, in order (for readers that need more than a passage).

    The id comes from a search result; no file path is read.
    """
    from forge.core import qdrant_client

    try:
        chunks = await asyncio.to_thread(qdrant_client.get_document_chunks, document_id, with_vectors=False)
    except qdrant_client.VectorStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Vector database unavailable: {exc}") from exc
    if not chunks:
        raise HTTPException(status_code=404, detail="No document with that id")
    first = chunks[0]["payload"]
    return {
        "document_id": document_id,
        "source": first.get("source", ""),
        "title": first.get("title", ""),
        "expert": first.get("expert", ""),
        "chunk_count": len(chunks),
        "chunks": [{"chunk_index": c["payload"].get("chunk_index", 0), "text": c["text"]} for c in chunks],
    }
