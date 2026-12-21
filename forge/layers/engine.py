"""Layered context engine -- graph-enriched, budget-aware retrieval.

Builds a multi-layer context window for the LLM:
    Layer 0 -- System identity / persona
    Layer 1 -- Graph context (PageRank rankings + contradictions)
    Layer 2 -- Vector-search chunks (compressed only on request)
    Layer 3 -- Deep search (uncompressed, highest-relevance chunks)
"""
import logging
import re

from pydantic import BaseModel, Field

from forge.layers.compressor import compress
from forge.layers.ranker import allocate_budget, estimate_tokens, truncate_to_budget

logger = logging.getLogger(__name__)

# Default system identity for layer 0
_DEFAULT_IDENTITY = (
    "You are NeuralForge, an expert knowledge assistant. "
    "Answer using only the context provided below. "
    "Cite experts by name when possible. "
    "Each passage shows the date its document was last modified. When passages give different "
    "figures or statements for the same thing, the passage from the most recently modified document "
    "is the current one: answer with it, and mention an older figure only as an earlier one that has "
    "been superseded. A passage marked CURRENT VERSION is from the newest version of a document that "
    "exists in several versions: it is authoritative over notes, registers and logs that quote "
    "figures from earlier versions. Never present an older figure as the current one."
)


class LayeredContext(BaseModel):
    """Assembled context across all four layers."""

    query: str = ""
    layer_0: str = ""   # Identity / system prompt
    layer_1: str = ""   # Graph context (rankings + contradictions)
    layer_2: str = ""   # Chunks from vector search
    layer_3: str = ""   # Deep search uncompressed chunks
    total_tokens: int = 0
    layers_used: list[int] = Field(default_factory=list)
    experts_referenced: list[str] = Field(default_factory=list)

    def as_text(self) -> str:
        """Concatenate all layers into a single context string."""
        parts: list[str] = []
        if self.layer_0:
            parts.append(self.layer_0)
        if self.layer_1:
            parts.append(f"[Graph Context]\n{self.layer_1}")
        if self.layer_2:
            parts.append(f"[Retrieved Context]\n{self.layer_2}")
        if self.layer_3:
            parts.append(f"[Deep Search]\n{self.layer_3}")
        return "\n\n".join(parts)


async def get_context(
    query: str,
    max_tokens: int = 4000,
    max_layer: int = 3,
    expert_filter: str | None = None,
    compress_chunks: bool = False,
    identity: str | None = None,
    graph_engine=None,
    search_fn=None,
    deep_search_fn=None,
    passages: int = 10,
) -> LayeredContext:
    """Build a layered context window for the given query.

    Parameters
    ----------
    query:
        The user query.
    max_tokens:
        Maximum total token budget across all layers.
    max_layer:
        Highest layer to populate (0-3).
    expert_filter:
        Optional expert name to filter search results.
    compress_chunks:
        Whether to apply AAAK compression to layer 2 chunks.
    identity:
        Custom system identity for layer 0. Defaults to the
        built-in NeuralForge identity.
    graph_engine:
        A ``GraphEngine`` instance for layer 1 (PageRank, contradictions).
    search_fn:
        Async callable ``(query, limit, expert) -> list[dict]``
        for layer 2 vector search.
    deep_search_fn:
        Async callable ``(query, limit, expert) -> list[dict]``
        for layer 3 deep search.

    Returns
    -------
    LayeredContext
        Assembled context with budget-aware content in each layer.
    """
    ctx = LayeredContext(query=query)
    experts_seen: set[str] = set()
    layers_used: list[int] = []

    # ----------------------------------------------------------
    # Layer 0: Identity
    # ----------------------------------------------------------
    if max_layer >= 0:
        ctx.layer_0 = identity or _DEFAULT_IDENTITY
        layers_used.append(0)

    # Compute actual token counts for known layers
    identity_tokens = estimate_tokens(ctx.layer_0)

    # ----------------------------------------------------------
    # Layer 1: Graph context
    # ----------------------------------------------------------
    graph_text = ""
    if max_layer >= 1 and graph_engine is not None:
        graph_text = _build_graph_context(query, graph_engine, expert_filter)
        if graph_text:
            layers_used.append(1)
            # Extract expert names from graph context
            experts_seen.update(_get_expert_rankings(query, graph_engine, expert_filter))

    graph_tokens = estimate_tokens(graph_text)

    # ----------------------------------------------------------
    # Allocate budget
    # ----------------------------------------------------------
    budget = allocate_budget(
        max_tokens=max_tokens,
        max_layer=max_layer,
        identity_tokens=identity_tokens,
        graph_tokens=graph_tokens,
    )

    # Apply budget to layer 0
    if 0 in budget:
        ctx.layer_0 = truncate_to_budget(ctx.layer_0, budget[0])

    # Apply budget to layer 1
    if 1 in budget and graph_text:
        ctx.layer_1 = truncate_to_budget(graph_text, budget[1])

    # ----------------------------------------------------------
    # Layer 2: Retrieved chunks
    # ----------------------------------------------------------
    if max_layer >= 2 and search_fn is not None and budget.get(2, 0) > 0:
        text = await _retrieved_layer(
            search_fn, query, limit=passages, expert_filter=expert_filter, budget=budget[2],
            experts_seen=experts_seen, compress_chunks=compress_chunks, name="Layer 2 search",
        )
        if text is not None:
            ctx.layer_2 = text
            layers_used.append(2)

    # ----------------------------------------------------------
    # Layer 3: Deep search (uncompressed)
    # ----------------------------------------------------------
    if max_layer >= 3 and deep_search_fn is not None and budget.get(3, 0) > 0:
        text = await _retrieved_layer(
            deep_search_fn, query, limit=5, expert_filter=expert_filter, budget=budget[3],
            experts_seen=experts_seen, compress_chunks=False, name="Layer 3 deep search",
        )
        if text is not None:
            ctx.layer_3 = text
            layers_used.append(3)

    # ----------------------------------------------------------
    # Finalize
    # ----------------------------------------------------------
    ctx.layers_used = layers_used
    ctx.experts_referenced = sorted(experts_seen)
    ctx.total_tokens = (
        estimate_tokens(ctx.layer_0)
        + estimate_tokens(ctx.layer_1)
        + estimate_tokens(ctx.layer_2)
        + estimate_tokens(ctx.layer_3)
    )

    return ctx


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

async def _retrieved_layer(
    search, query: str, *, limit: int, expert_filter: str | None, budget: int,
    experts_seen: set[str], compress_chunks: bool, name: str,
) -> str | None:
    """The text of a retrieval layer, or None when it found nothing or failed.

    *search* is called as ``search(query, limit=..., expert=...)``. The experts of the chunks it
    returns are added to *experts_seen*. A failure is logged and leaves the layer out; the other
    layers are still built.
    """
    try:
        chunks = await search(query, limit=limit, expert=expert_filter)
        if not chunks:
            return None
        chunk_texts = _format_chunks(chunks)
        experts_seen.update(c["expert"] for c in chunks if c.get("expert"))
        combined = "\n\n".join(chunk_texts)
        if compress_chunks:
            combined = compress(combined, level=1)
        return truncate_to_budget(combined, budget)
    except Exception:
        logger.exception("%s failed", name)
        return None


def _graph_topics(query: str) -> list[str]:
    """Topics to look up in the graph: the full query, then its keywords.

    Graph topic matching is a substring match on node names and edge
    metadata, so a whole question ("When is the Alpha go-live?") almost
    never matches; its keywords ("alpha", "go-live") do.
    """
    from forge.core.retrieval import extract_keywords

    topics = [query]
    for kw in extract_keywords(query):
        if kw not in topics:
            topics.append(kw)
    return topics


def _merged_rankings(query: str, graph_engine) -> list:
    """Authority rankings across all query topics (best score per entity)."""
    best: dict = {}
    for topic in _graph_topics(query):
        for r in graph_engine.expert_authority(topic):
            if r.expert_name not in best or r.score > best[r.expert_name].score:
                best[r.expert_name] = r
    return sorted(best.values(), key=lambda r: r.score, reverse=True)


def _merged_contradictions(query: str, graph_engine) -> list:
    """Contradictions across all query topics, de-duplicated by edge."""
    seen: set = set()
    out = []
    for topic in _graph_topics(query):
        for c in graph_engine.find_contradictions(topic=topic):
            key = (c.edge_a.id, c.edge_b.id)
            if key not in seen:
                seen.add(key)
                out.append(c)
    return out


def _build_graph_context(
    query: str, graph_engine, expert_filter: str | None = None
) -> str:
    """Build graph context text from PageRank and contradictions."""
    parts: list[str] = []

    # Expert rankings
    try:
        rankings = _merged_rankings(query, graph_engine)
        if expert_filter:
            rankings = [
                r for r in rankings
                if r.expert_name.lower() == expert_filter.lower()
            ]
        if rankings:
            lines = ["Expert Authority Rankings:"]
            for r in rankings[:5]:
                lines.append(
                    f"  - {r.expert_name}: score={r.score:.4f} "
                    f"(edges={r.edge_count})"
                )
            parts.append("\n".join(lines))
    except Exception:
        logger.warning("Failed to get expert rankings", exc_info=True)

    # Contradictions
    try:
        contradictions = _merged_contradictions(query, graph_engine)
        if contradictions:
            lines = ["Known Contradictions:"]
            for c in contradictions[:3]:
                lines.append(f"  - {c.explanation}")
            parts.append("\n".join(lines))
    except Exception:
        logger.warning("Failed to get contradictions", exc_info=True)

    return "\n\n".join(parts)


def _get_expert_rankings(
    query: str, graph_engine, expert_filter: str | None = None
) -> list[str]:
    """Extract expert names from authority rankings."""
    try:
        rankings = _merged_rankings(query, graph_engine)
        if expert_filter:
            rankings = [
                r for r in rankings
                if r.expert_name.lower() == expert_filter.lower()
            ]
        return [r.expert_name for r in rankings[:5]]
    except Exception:  # the same failure is already logged where the graph text is built
        logger.debug("Could not get expert rankings", exc_info=True)
        return []


def chunks_in_context(chunks: list[dict], context_text: str) -> list[dict]:
    """The chunks whose block is in *context_text*, which holds the blocks in order.

    Chunks cut off by the token budget never reach the model, so they are not sources.
    Blocks are matched one after the other and each match is skipped over, so two chunks with
    the same header are told apart. Only the last block can be cut short; it is matched by its header.
    """
    included, pos = [], 0
    for chunk, block in zip(chunks, _format_chunks(chunks)):
        at = context_text.find(block, pos)
        if at >= 0:
            pos = at + len(block)
        else:
            header = block.split("\n", 1)[0]
            at = context_text.find(header, pos)
            if at < 0:
                continue
            pos = at + len(header)
        included.append(chunk)
    return included


def _format_chunks(chunks: list[dict]) -> list[str]:
    """Format search result chunks into readable text blocks."""
    formatted: list[str] = []
    for chunk in chunks:
        expert = chunk.get("expert", "unknown")
        title = chunk.get("title", "")
        text = chunk.get("text", "")
        score = chunk.get("score", 0.0)

        header = f"[{expert}]"
        if title:
            header += f" {title}"
        header += f" (score: {score:.3f})"
        modified = str(chunk.get("modified_at") or "")[:10]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", modified):
            header += f" (modified: {modified})"
        if chunk.get("current_version"):
            header += " [CURRENT VERSION: the newest of several versions]"
        if chunk.get("predates_current_version"):
            header += " [PREDATES THE CURRENT VERSION: may quote earlier figures]"
        if chunk.get("superseded"):
            header += " [SUPERSEDED: an older version, a newer one exists]"

        formatted.append(f"{header}\n{text}")

    return formatted
