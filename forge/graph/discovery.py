"""Auto-discover relationships between entities via LLM classification.

Compares chunks from pairs of experts to find agreements, disagreements,
and shared topics, then creates graph edges representing those
relationships.
"""
import logging
import re
from collections import Counter
from typing import Optional

from forge.config import DISCOVERY_CONFIDENCE_FLOOR
from forge.core import llm_client, qdrant_client, retrieval
from forge.core.retrieval import STOP_WORDS
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeType

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT = (
    "Given excerpts from two sources on {topic}, classify their "
    "relationship as one of: agrees, disagrees, extends, or unrelated.\n"
    "Use only the excerpts. 'disagrees' means they make incompatible claims "
    "about the same thing.\n\n"
    "Source A ({expert_a}):\n{text_a}\n\n"
    "Source B ({expert_b}):\n{text_b}\n\n"
    "Respond with JSON: {{\"relationship\": \"...\", \"confidence\": 0.0-1.0, "
    "\"summary\": \"brief explanation\"}}"
)

# Classifier label -> graph edge type (see docs/GRAPH_ALGORITHMS.md)
RELATIONSHIP_TO_EDGE = {
    "agrees": "agrees_with",
    "disagrees": "contradicts",
    "extends": "derived_from",
}


async def discover_pair(
    expert_a: str,
    expert_b: str,
    topic: str,
) -> Optional[dict]:
    """Discover the relationship between two experts on a given topic.

    Retrieves the top chunks for each entity on the topic (hybrid search,
    reranked), asks the chat model to classify the relationship, and applies
    the confidence floor.

    Parameters
    ----------
    expert_a:
        Name of the first expert.
    expert_b:
        Name of the second expert.
    topic:
        The topic to compare on.

    Returns
    -------
    dict or None
        Relationship dict with ``expert_a``, ``expert_b``, ``topic``,
        ``relationship``, ``confidence``, ``summary`` and ``evidence``
        (chunk ids from both sides) keys.
        None if classification fails or confidence is below floor.
    """
    chunks_a = await retrieval.hybrid_search(topic, limit=3, expert=expert_a)
    chunks_b = await retrieval.hybrid_search(topic, limit=3, expert=expert_b)

    if not chunks_a or not chunks_b:
        logger.debug(
            "No chunks found for pair %s/%s on topic %r",
            expert_a, expert_b, topic,
        )
        return None

    # Build text excerpts
    text_a = "\n".join(c["text"] for c in chunks_a if c.get("text"))
    text_b = "\n".join(c["text"] for c in chunks_b if c.get("text"))

    if not text_a or not text_b:
        return None

    # Classify via the chat model
    prompt = CLASSIFICATION_PROMPT.format(
        topic=topic,
        expert_a=expert_a,
        expert_b=expert_b,
        text_a=text_a,
        text_b=text_b,
    )

    result = await llm_client.classify_json(prompt)
    if result is None:
        logger.warning("LLM classification failed for %s vs %s", expert_a, expert_b)
        return None

    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < DISCOVERY_CONFIDENCE_FLOOR:
        logger.debug(
            "Confidence %.2f below floor %.2f for %s vs %s on %s",
            confidence, DISCOVERY_CONFIDENCE_FLOOR,
            expert_a, expert_b, topic,
        )
        return None

    return {
        "expert_a": expert_a,
        "expert_b": expert_b,
        "topic": topic,
        "relationship": result.get("relationship", "unrelated"),
        "confidence": confidence,
        "summary": result.get("summary", ""),
        "evidence": [str(c.get("id")) for c in chunks_a + chunks_b if c.get("id") is not None],
    }


def create_edge_from_discovery(engine: GraphEngine, result: dict):
    """Create a graph edge from a discovery result.

    ``unrelated`` (or any unknown label) creates no edge.  Returns the
    created :class:`Edge` or None.

    Parameters
    ----------
    engine:
        The graph engine to add the edge to.
    result:
        Discovery result dict from :func:`discover_pair`.
    """
    label = str(result.get("relationship", "")).lower()
    edge_type = RELATIONSHIP_TO_EDGE.get(label)
    if edge_type is None and label in {e.value for e in EdgeType}:
        edge_type = label  # already an edge type (manual / API callers)
    if edge_type is None:
        return None
    edge = engine.add_relationship(
        result["expert_a"],
        result["expert_b"],
        rel_type=edge_type,
        topic=result["topic"],
        confidence=result["confidence"],
        summary=result.get("summary", ""),
        evidence=result.get("evidence", []),
    )
    logger.info(
        "Created edge: %s -[%s]-> %s (topic=%s, conf=%.2f)",
        result["expert_a"],
        result["relationship"],
        result["expert_b"],
        result["topic"],
        result["confidence"],
    )
    return edge


def _title_keywords(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w for w in words if len(w) >= 4 and w not in STOP_WORDS}


def get_shared_topics(expert_a: str, expert_b: str) -> list[str]:
    """Find topics two entities both have documents about.

    Returns exact shared titles first, then shared title keywords (4+
    characters, stop words removed), most common first.  Upstream only
    matched identical titles, which almost never happens across two
    people's or teams' documents.
    """
    def _get_titles(expert: str) -> list[str]:
        """Scroll Qdrant and collect unique titles for an entity."""
        titles: set[str] = set()
        try:
            payload = {
                "limit": 256,
                "with_payload": ["title"],
                "with_vector": False,
                "filter": {
                    "must": [
                        {"key": "creator", "match": {"value": expert}}
                    ]
                },
            }
            resp = qdrant_client._post(
                f"/collections/{qdrant_client.QDRANT_COLLECTION}/points/scroll",
                json=payload,
            )
            resp.raise_for_status()
            points = resp.json().get("result", {}).get("points", [])
            for pt in points:
                title = (pt.get("payload") or {}).get("title", "")
                if title:
                    titles.add(title.lower())
        except Exception:
            logger.exception("Error fetching titles for %s", expert)
        return sorted(titles)

    titles_a = _get_titles(expert_a)
    titles_b = _get_titles(expert_b)
    exact = sorted(set(titles_a) & set(titles_b))

    counts_a: Counter = Counter(k for t in titles_a for k in _title_keywords(t))
    counts_b: Counter = Counter(k for t in titles_b for k in _title_keywords(t))
    shared = set(counts_a) & set(counts_b)
    keywords = sorted(shared, key=lambda k: (-(counts_a[k] + counts_b[k]), k))
    return exact + [k for k in keywords if k not in exact]
