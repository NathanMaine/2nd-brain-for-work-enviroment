"""Graph bootstrap -- populate graph on first startup.

Scans Qdrant for existing creators and builds expert nodes plus
a set of common concept nodes so the graph is ready for discovery.
"""
import logging
import os

from forge.core import qdrant_client
from forge.graph.engine import GraphEngine

logger = logging.getLogger(__name__)

# Upstream seeded 20 generic AI/tech concepts on first boot.  For a work
# knowledge base those are noise in communities and rankings, so seeding
# is opt-in: BOOTSTRAP_CONCEPTS="widget,gizmo,..." (comma-separated),
# or BOOTSTRAP_CONCEPTS=default for the upstream list below.
UPSTREAM_DEFAULT_CONCEPTS = [
    "machine learning",
    "deep learning",
    "natural language processing",
    "computer vision",
    "reinforcement learning",
    "data engineering",
    "cybersecurity",
    "cloud computing",
    "distributed systems",
    "software architecture",
    "devops",
    "database systems",
    "ethics in AI",
    "robotics",
    "quantum computing",
    "blockchain",
    "internet of things",
    "edge computing",
    "data privacy",
    "human computer interaction",
]


def _configured_concepts() -> list[str]:
    raw = os.environ.get("BOOTSTRAP_CONCEPTS", "").strip()
    if not raw:
        return []
    if raw.lower() == "default":
        return list(UPSTREAM_DEFAULT_CONCEPTS)
    return [c.strip() for c in raw.split(",") if c.strip()]



def bootstrap_graph(engine: GraphEngine) -> dict:
    """Populate the graph on first startup.

    Only runs if the graph is empty.  Scans Qdrant for existing creator
    names, creates expert nodes for each, and seeds any concepts listed in
    ``BOOTSTRAP_CONCEPTS``.

    Parameters
    ----------
    engine:
        The :class:`GraphEngine` to populate.

    Returns
    -------
    dict
        Summary with ``experts_created``, ``concepts_created``,
        ``skipped`` (bool -- True if graph was non-empty), and
        ``expert_names`` list.
    """
    result = {
        "experts_created": 0,
        "concepts_created": 0,
        "skipped": False,
        "expert_names": [],
    }

    if not engine.is_empty():
        logger.info("Graph already populated (%d nodes), skipping bootstrap", engine.node_count())
        result["skipped"] = True
        return result

    # Scan Qdrant for creators
    creators = qdrant_client.get_all_expert_names()
    for name in creators:
        engine.add_expert(name)
        result["experts_created"] += 1
        result["expert_names"].append(name)

    # Seed concept nodes (opt-in, see BOOTSTRAP_CONCEPTS)
    for concept in _configured_concepts():
        engine.add_concept(concept)
        result["concepts_created"] += 1

    logger.info(
        "Bootstrap complete: %d experts, %d concepts",
        result["experts_created"],
        result["concepts_created"],
    )
    return result
