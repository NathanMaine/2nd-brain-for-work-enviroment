"""MCP tool definitions and dispatch table.

Tools for hybrid search, layered context, graph queries and algorithms,
compare / judge, claim-level contradiction scans, adding knowledge, and
knowledge-folder sync.  Each tool is an async function returning JSON text.
"""
import json
import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _get_engine():
    from forge.api.main import get_graph_engine
    return get_graph_engine()


def _get_guardrails():
    from forge.api.main import get_guardrails_engine
    return get_guardrails_engine()


# -----------------------------------------------------------------------
# Tool implementations
# -----------------------------------------------------------------------

async def search_experts(query: str, limit: int = 10, expert: Optional[str] = None) -> str:
    """Hybrid search (vector + BM25 + rerank) across the knowledge base."""
    from forge.core import embeddings
    from forge.core.retrieval import RetrievalUnavailable, hybrid_search
    vec = await embeddings.get_embedding(query)
    if vec is None:
        return json.dumps({"results": [], "error": "Embedding failed (is the embedding server running?)"})
    try:
        results = await hybrid_search(query, limit=limit, expert=expert, vector=vec, strict=True)
    except RetrievalUnavailable as exc:
        return json.dumps({"results": [], "error": f"Search unavailable: {exc}"})
    return json.dumps({"results": results, "count": len(results)}, default=str)


async def review_question(question: str) -> str:
    """Answer a question in review mode (draft, three searches, compare source groups, challenge, revise)."""
    from forge.core import review
    from forge.core.retrieval import RetrievalUnavailable
    try:
        result = await review.run_review(question)
    except RetrievalUnavailable as exc:
        return json.dumps({"error": f"Search unavailable: {exc}"})
    return json.dumps({**result, "text": review.format_review(result)}, default=str)


async def list_experts() -> str:
    """List all known experts in the knowledge graph."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"experts": [], "error": "Engine not initialized"})
    experts = engine.get_all_experts()
    return json.dumps({
        "experts": [{"id": e.id, "name": e.name} for e in experts],
        "count": len(experts),
    })


async def stats() -> str:
    """Get graph and knowledge base statistics."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    graph_stats = engine.store.get_stats()
    return json.dumps(graph_stats.model_dump())


async def get_context(
    query: str,
    max_tokens: int = 4000,
    expert: Optional[str] = None,
) -> str:
    """Get layered context for a query (for LLM consumption)."""
    from forge.core.retrieval import make_search_fn
    from forge.layers.engine import get_context as _get_context

    engine = _get_engine()
    errors: list[str] = []
    _search_fn = make_search_fn(errors=errors)

    ctx = await _get_context(
        query=query,
        max_tokens=max_tokens,
        expert_filter=expert,
        graph_engine=engine,
        search_fn=_search_fn,
    )
    result = {
        "context": ctx.as_text(),
        "total_tokens": ctx.total_tokens,
        "layers_used": ctx.layers_used,
        "experts_referenced": ctx.experts_referenced,
    }
    if errors:
        result["error"] = f"Search unavailable, context is incomplete: {errors[0]}"
    return json.dumps(result)


async def add_node(
    name: str,
    node_type: str,
    description: Optional[str] = None,
) -> str:
    """Add a node to the knowledge graph."""
    from forge.graph.models import NodeType
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    try:
        nt = NodeType(node_type)
    except ValueError:
        return json.dumps({"error": f"Invalid node_type: {node_type}"})
    node = engine.add_node(name=name, node_type=nt, description=description)
    engine.store.save()
    return json.dumps({"node": node.model_dump()})


async def add_edge(
    source_id: str,
    target_id: str,
    edge_type: str,
    weight: float = 1.0,
    confidence: float = 1.0,
) -> str:
    """Add an edge to the knowledge graph."""
    from forge.graph.models import EdgeType
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    try:
        et = EdgeType(edge_type)
    except ValueError:
        return json.dumps({"error": f"Invalid edge_type: {edge_type}"})
    edge = engine.add_edge(
        source_id=source_id,
        target_id=target_id,
        edge_type=et,
        weight=weight,
        confidence=confidence,
    )
    engine.store.save()
    return json.dumps({"edge": edge.model_dump()})


async def update_edge(
    edge_id: str,
    weight: Optional[float] = None,
    confidence: Optional[float] = None,
) -> str:
    """Update an existing edge."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    fields = {}
    if weight is not None:
        fields["weight"] = weight
    if confidence is not None:
        fields["confidence"] = confidence
    edge = engine.store.update_edge(edge_id, **fields)
    if edge is None:
        return json.dumps({"error": "Edge not found"})
    engine.store.save()
    return json.dumps({"edge": edge.model_dump()})


async def expire_edge(edge_id: str) -> str:
    """Mark an edge as expired (soft delete)."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    edge = engine.store.expire_edge(edge_id)
    if edge is None:
        return json.dumps({"error": "Edge not found"})
    engine.store.save()
    engine.force_reload()
    return json.dumps({"edge": edge.model_dump()})


async def query_graph(
    query: str,
    node_type: Optional[str] = None,
    limit: int = 20,
) -> str:
    """Search nodes in the graph by name."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    nodes = engine.store.search_nodes(query, node_type=node_type, limit=limit)
    return json.dumps({
        "nodes": [n.model_dump() for n in nodes],
        "count": len(nodes),
    })


async def traverse_graph(
    node_id: str,
    depth: int = 2,
) -> str:
    """BFS traversal from a node."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    result = engine.traverse(node_id, depth=depth)
    return json.dumps(result.model_dump())


async def find_contradictions(topic: Optional[str] = None) -> str:
    """Find contradictions in the knowledge graph."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    contradictions = engine.find_contradictions(topic=topic)
    return json.dumps({
        "contradictions": [c.model_dump() for c in contradictions],
        "count": len(contradictions),
    })


async def find_experts_for(topic: str) -> str:
    """Find experts ranked by authority on a topic."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    rankings = engine.expert_authority(topic)
    return json.dumps({
        "topic": topic,
        "rankings": [r.model_dump() for r in rankings],
    })


async def graph_timeline(since: str, topic: Optional[str] = None, basis: str = "document") -> str:
    """Get edges that changed since a given date, dated by their documents by default."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    try:
        dated = engine.timeline(since, topic=topic, basis=basis)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    return json.dumps({
        "since": since,
        "basis": basis,
        "edges": [{**e.model_dump(), "event_date": when, "date_source": source}
                  for e, when, source in dated],
        "count": len(dated),
    })


async def pagerank() -> str:
    """Compute PageRank scores."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    scores = engine.pagerank()
    enriched = []
    for node_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        node = engine.store.get_node(node_id)
        enriched.append({
            "node_id": node_id,
            "name": node.name if node else "unknown",
            "score": score,
        })
    return json.dumps({"pagerank": enriched})


async def communities() -> str:
    """Detect communities using Louvain algorithm."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    comms = engine.find_communities()
    groups: dict[int, list[str]] = {}
    members: dict[int, list[dict]] = {}
    for node_id, cid in comms.items():
        groups.setdefault(cid, []).append(node_id)
        node = engine.store.get_node(node_id)
        members.setdefault(cid, []).append({
            "id": node_id,
            "name": node.name if node else "unknown",
            "type": node.node_type.value if node else "unknown",
        })
    return json.dumps({"communities": groups, "members": members, "num_communities": len(groups)})


async def shortest_path(source_id: str, target_id: str) -> str:
    """Find shortest path between two nodes."""
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    path = engine.shortest_path(source_id, target_id)
    return json.dumps({"path": path, "length": max(0, len(path) - 1), "found": len(path) > 0})


async def compare_experts(a: str, b: str, topic: str, persist: bool = False) -> str:
    """Compare two entities on a topic with cited evidence from both sides."""
    from forge.graph.analysis import compare_entities
    return json.dumps(await compare_entities(a, b, topic, engine=_get_engine(), persist=persist), default=str)


async def judge_claim(claim: str, topic: Optional[str] = None, expert: Optional[str] = None) -> str:
    """Judge a claim against the knowledge base (supported / contradicted / insufficient)."""
    from forge.graph.analysis import judge_claim as _judge
    return json.dumps(await _judge(claim, topic=topic, expert=expert), default=str)


async def scan_contradictions(topic: str, limit: int = 12) -> str:
    """Claim-level contradiction scan across documents on a topic."""
    from forge.graph.analysis import ContradictionCheckIncomplete
    from forge.graph.analysis import scan_contradictions as _scan
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    from forge.core.retrieval import RetrievalUnavailable
    try:
        conflicts = await _scan(engine, topic, limit=limit)
    except RetrievalUnavailable as exc:
        return json.dumps({"error": str(exc)})
    except ContradictionCheckIncomplete as exc:
        return json.dumps({"topic": topic, "error": str(exc), "conflicts": exc.conflicts,
                           "count": len(exc.conflicts), "incomplete": True}, default=str)
    return json.dumps({"topic": topic, "conflicts": conflicts, "count": len(conflicts)}, default=str)


async def add_knowledge(
    text: str,
    entity: str,
    entity_type: str = "concept",
    title: Optional[str] = None,
) -> str:
    """Store a note / update about an entity in the knowledge base."""
    from forge.ingest.notes import add_note
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    try:
        result = await add_note(engine, text, entity, entity_type=entity_type, title=title)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    return json.dumps(result, default=str)


async def sync_knowledge() -> str:
    """Run an incremental sync of the mounted knowledge folder now."""
    from forge.ingest.folder_sync import sync_folder
    engine = _get_engine()
    if engine is None:
        return json.dumps({"error": "Engine not initialized"})
    return json.dumps(await sync_folder(engine), default=str)


async def auto_capture_status() -> str:
    """Get auto-capture system status."""
    from forge.api.routes.ingest import _auto_capture_stats
    return json.dumps(_auto_capture_stats)


# -----------------------------------------------------------------------
# Tool definitions (MCP schema)
# -----------------------------------------------------------------------

_NODE_TYPES = [
    "expert", "concept", "technique", "tool", "dataset", "model", "paper", "institution",
    "project", "system", "decision", "team", "customer", "product", "document",
]

TOOL_DEFINITIONS = [
    {
        "name": "search_experts",
        "description": "Hybrid search (vector + keyword + reranker) across the knowledge base",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max results", "default": 10},
                "expert": {"type": "string", "description": "Restrict to one entity"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "review_question",
        "description": ("Answer a question in review mode: draft an answer, search from three angles "
                        "(approach, alternatives, risks), compare what each source group says, challenge the "
                        "draft, and return a revised answer with a confidence level and the steps. Slower and "
                        "costlier than search_experts (up to 7 model calls); use it for decisions and "
                        "'what is the best way to' questions."),
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "The question to review"}},
            "required": ["question"],
        },
    },
    {
        "name": "list_experts",
        "description": "List all known experts in the knowledge graph",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "stats",
        "description": "Get graph and knowledge base statistics",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_context",
        "description": "Get layered RAG context for a query",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Query to get context for"},
                "max_tokens": {"type": "integer", "default": 4000},
                "expert": {"type": "string", "description": "Filter by expert name"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "add_node",
        "description": "Add a node to the knowledge graph",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "node_type": {"type": "string", "enum": _NODE_TYPES},
                "description": {"type": "string"},
            },
            "required": ["name", "node_type"],
        },
    },
    {
        "name": "add_edge",
        "description": "Add an edge between two nodes in the knowledge graph",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_id": {"type": "string"},
                "target_id": {"type": "string"},
                "edge_type": {"type": "string"},
                "weight": {"type": "number", "default": 1.0, "minimum": 0, "maximum": 1},
                "confidence": {"type": "number", "default": 1.0, "minimum": 0, "maximum": 1},
            },
            "required": ["source_id", "target_id", "edge_type"],
        },
    },
    {
        "name": "update_edge",
        "description": "Update an existing edge's weight or confidence",
        "inputSchema": {
            "type": "object",
            "properties": {
                "edge_id": {"type": "string"},
                "weight": {"type": "number", "minimum": 0, "maximum": 1},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["edge_id"],
        },
    },
    {
        "name": "expire_edge",
        "description": "Mark an edge as expired (soft delete)",
        "inputSchema": {
            "type": "object",
            "properties": {"edge_id": {"type": "string"}},
            "required": ["edge_id"],
        },
    },
    {
        "name": "query_graph",
        "description": "Search nodes in the graph by name",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "node_type": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "traverse_graph",
        "description": "BFS traversal from a node up to N hops",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "depth": {"type": "integer", "default": 2},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "find_contradictions",
        "description": "Find contradictions in the knowledge graph",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string"}},
        },
    },
    {
        "name": "find_experts_for",
        "description": "Find experts ranked by authority on a topic",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string"}},
            "required": ["topic"],
        },
    },
    {
        "name": "graph_timeline",
        "description": ("Get edges that changed since a given date. By default an edge is dated by "
                        "its documents' modified dates (basis=document); basis=recorded dates it "
                        "by when it was created"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "since": {"type": "string", "description": "ISO date string"},
                "topic": {"type": "string"},
                "basis": {"type": "string", "enum": ["document", "recorded"]},
            },
            "required": ["since"],
        },
    },
    {
        "name": "pagerank",
        "description": "Compute PageRank scores for all nodes",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "communities",
        "description": "Detect communities using Louvain algorithm",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "shortest_path",
        "description": "Find shortest path between two nodes",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_id": {"type": "string"},
                "target_id": {"type": "string"},
            },
            "required": ["source_id", "target_id"],
        },
    },
    {
        "name": "auto_capture_status",
        "description": "Get auto-capture system status",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "compare_experts",
        "description": "Compare what two entities (people, teams, projects...) say about a topic, with cited evidence",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"},
                "topic": {"type": "string"},
                "persist": {"type": "boolean", "default": False, "description": "Store the verdict as a graph edge"},
            },
            "required": ["a", "b", "topic"],
        },
    },
    {
        "name": "judge_claim",
        "description": "Check a statement against the knowledge base: supported, contradicted, or insufficient evidence",
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "topic": {"type": "string", "description": "Retrieve evidence for this instead of the claim"},
                "expert": {"type": "string", "description": "Restrict evidence to one entity"},
            },
            "required": ["claim"],
        },
    },
    {
        "name": "scan_contradictions",
        "description": "Find documents that make incompatible claims about a topic (stores findings in the graph)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "limit": {"type": "integer", "default": 12},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "add_knowledge",
        "description": "Save a note, update, or decision about a project, person, team, system, customer or product",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "entity": {"type": "string", "description": "Who or what the note is about"},
                "entity_type": {"type": "string", "enum": _NODE_TYPES, "default": "concept"},
                "title": {"type": "string"},
            },
            "required": ["text", "entity"],
        },
    },
    {
        "name": "sync_knowledge",
        "description": "Re-scan the synced knowledge folder now and ingest new or changed files",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

# -----------------------------------------------------------------------
# Argument validation
# -----------------------------------------------------------------------

_SCHEMAS: dict[str, dict[str, Any]] = {t["name"]: t["inputSchema"] for t in TOOL_DEFINITIONS}  # type: ignore[misc]


def _coerce(value, spec: dict):
    """Return *value* as the schema type (LLM clients often send numbers as text)."""
    kind = spec.get("type")
    if kind == "string" and isinstance(value, str):
        return value
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if value in ("true", "false"):
            return value == "true"
    if kind in ("integer", "number") and not isinstance(value, bool) \
            and isinstance(value, (int, float, str)):
        number = float(value)
        if not math.isfinite(number) or (kind == "integer" and not number.is_integer()):
            raise ValueError
        if not spec.get("minimum", number) <= number <= spec.get("maximum", number):
            raise ValueError
        return int(number) if kind == "integer" else number
    raise ValueError


def validate_arguments(tool: str, args) -> dict:
    """Check *args* against the tool's inputSchema. Raises ValueError with a plain reason."""
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    schema = _SCHEMAS[tool]
    properties = schema.get("properties", {})
    unknown = sorted(set(args) - set(properties))
    if unknown:
        raise ValueError(f"unknown argument(s): {', '.join(unknown)}")
    missing = [k for k in schema.get("required", []) if args.get(k) is None]
    if missing:
        raise ValueError(f"missing required argument(s): {', '.join(missing)}")
    clean = {}
    for key, value in args.items():
        if value is None:  # an omitted optional argument sent as null
            continue
        try:
            clean[key] = _coerce(value, properties[key])
        except (ValueError, OverflowError):
            expected = properties[key].get("type")
            raise ValueError(f"argument '{key}' must be a valid {expected}") from None
    return clean


# -----------------------------------------------------------------------
# Dispatch table
# -----------------------------------------------------------------------

TOOL_DISPATCH = {
    "search_experts": search_experts,
    "review_question": review_question,
    "list_experts": list_experts,
    "stats": stats,
    "get_context": get_context,
    "add_node": add_node,
    "add_edge": add_edge,
    "update_edge": update_edge,
    "expire_edge": expire_edge,
    "query_graph": query_graph,
    "traverse_graph": traverse_graph,
    "find_contradictions": find_contradictions,
    "find_experts_for": find_experts_for,
    "graph_timeline": graph_timeline,
    "pagerank": pagerank,
    "communities": communities,
    "shortest_path": shortest_path,
    "auto_capture_status": auto_capture_status,
    "compare_experts": compare_experts,
    "judge_claim": judge_claim,
    "scan_contradictions": scan_contradictions,
    "add_knowledge": add_knowledge,
    "sync_knowledge": sync_knowledge,
}
