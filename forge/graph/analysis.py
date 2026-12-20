"""Compare, judge, and claim-level contradiction detection.

* :func:`compare_entities` -- evidence from two entities on a topic plus an
  LLM verdict (agrees / disagrees / extends / unrelated) with agreement and
  disagreement points and chunk citations; optionally persisted as an edge.
* :func:`judge_claim` / :func:`judge_against_chunks` -- verify a claim or an
  answer against retrieved evidence: supported / contradicted /
  insufficient, citing the chunks used.
* :func:`check_document_contradictions` -- when a document is ingested or
  changes, compare its chunks with the most similar chunks from *other*
  documents and record incompatible claims as ``contradicts`` edges
  between document nodes, with both excerpts as evidence.
* :func:`scan_contradictions` -- the same check on demand for a topic.

All LLM calls go through :func:`forge.core.llm_client.classify_json`; any
failure degrades to "no result" rather than raising.
"""
import asyncio
import logging
from typing import Optional

import numpy as np

import forge.config as config
from forge.core import llm_client, qdrant_client, retrieval, versions
from forge.graph.models import EdgeSource, EdgeType, NodeType

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 900

COMPARE_PROMPT = """Compare what two sources say about "{topic}".

Source A is "{name_a}". Excerpts:
{excerpts_a}

Source B is "{name_b}". Excerpts:
{excerpts_b}

Use only these excerpts. Cite excerpt labels like A1 or B2.
Respond with a JSON object:
{{"relationship": "agrees" | "disagrees" | "extends" | "unrelated",
  "confidence": 0.0-1.0,
  "summary": "one or two sentences",
  "agreements": ["point (A1, B2)", ...],
  "disagreements": [{{"a_says": "...", "b_says": "...", "cites": ["A1", "B1"]}}, ...]}}"""

JUDGE_PROMPT = """Decide whether the evidence supports this statement.

Statement:
{claim}

Evidence:
{evidence}

Rules: use only the evidence. "supported" means the evidence states or
directly implies it. "contradicted" means some evidence states something
incompatible. Otherwise "insufficient". Cite evidence labels like S1.
Respond with a JSON object:
{{"verdict": "supported" | "contradicted" | "insufficient",
  "confidence": 0.0-1.0,
  "explanation": "one or two sentences",
  "supporting": ["S1", ...],
  "contradicting": ["S2", ...]}}"""

CONFLICT_PROMPT = """Do these two passages make incompatible claims about the same subject
(for example different dates, owners, numbers, designs or decisions for the same thing)?
Different topics, added detail, or different emphasis are NOT conflicts.

Passage 1 (from "{title_a}", modified {date_a}):
{text_a}

Passage 2 (from "{title_b}", modified {date_b}):
{text_b}

Respond with a JSON object:
{{"conflict": true | false,
  "confidence": 0.0-1.0,
  "subject": "what the conflict is about (short)",
  "claim_1": "what passage 1 says",
  "claim_2": "what passage 2 says",
  "explanation": "one sentence"}}"""


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _excerpt(text: str) -> str:
    text = (text or "").strip()
    return text if len(text) <= _EXCERPT_CHARS else text[:_EXCERPT_CHARS] + "..."


def _label_chunks(prefix: str, chunks: list[dict]) -> tuple[str, dict[str, dict]]:
    lines, labels = [], {}
    for i, c in enumerate(chunks, 1):
        label = f"{prefix}{i}"
        labels[label] = c
        title = c.get("title") or c.get("source") or ""
        lines.append(f"[{label}] ({c.get('expert', '')}: {title})\n{_excerpt(c.get('text', ''))}")
    return "\n\n".join(lines), labels


def _cite(labels: dict[str, dict], refs) -> list[dict]:
    out = []
    for ref in refs or []:
        chunk = labels.get(str(ref).strip().strip("[]"))
        if chunk is not None:
            out.append({
                "label": str(ref).strip().strip("[]"),
                "expert": chunk.get("expert", ""),
                "title": chunk.get("title", ""),
                "source": chunk.get("source", ""),
                "chunk_id": chunk.get("id"),
            })
    return out


def _conf(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _public_chunk(c: dict) -> dict:
    return {
        "expert": c.get("expert", ""),
        "title": c.get("title", ""),
        "source": c.get("source", ""),
        "chunk_id": c.get("id"),
        "text": _excerpt(c.get("text", "")),
    }


# ----------------------------------------------------------------------
# Compare
# ----------------------------------------------------------------------

async def compare_entities(
    name_a: str,
    name_b: str,
    topic: str,
    engine=None,
    persist: bool = False,
    per_side: int = 4,
) -> dict:
    """Compare two entities (people, teams, projects...) on *topic*."""
    try:
        chunks_a = await retrieval.hybrid_search(topic, limit=per_side, expert=name_a, strict=True)
        chunks_b = await retrieval.hybrid_search(topic, limit=per_side, expert=name_b, strict=True)
    except retrieval.RetrievalUnavailable as exc:
        return {"a": name_a, "b": name_b, "topic": topic, "relationship": None,
                "confidence": 0.0, "summary": "", "error": str(exc),
                "agreements": [], "disagreements": [], "evidence_a": [], "evidence_b": [],
                "edge_id": None}
    result = {
        "a": name_a, "b": name_b, "topic": topic,
        "relationship": None, "confidence": 0.0, "summary": "",
        "agreements": [], "disagreements": [],
        "evidence_a": [_public_chunk(c) for c in chunks_a],
        "evidence_b": [_public_chunk(c) for c in chunks_b],
        "edge_id": None,
    }
    if not chunks_a or not chunks_b:
        missing = [n for n, c in ((name_a, chunks_a), (name_b, chunks_b)) if not c]
        result["summary"] = f"No knowledge found on this topic for: {', '.join(missing)}"
        return result

    text_a, labels_a = _label_chunks("A", chunks_a)
    text_b, labels_b = _label_chunks("B", chunks_b)
    labels = {**labels_a, **labels_b}
    verdict = await llm_client.classify_json(
        COMPARE_PROMPT.format(topic=topic, name_a=name_a, name_b=name_b,
                              excerpts_a=text_a, excerpts_b=text_b),
        max_tokens=1200,
    )
    if verdict is None:
        result["summary"] = "LLM unavailable or returned no parseable verdict"
        result["error"] = "llm unavailable"
        return result

    result["relationship"] = str(verdict.get("relationship", "unrelated")).lower()
    result["confidence"] = _conf(verdict.get("confidence"))
    result["summary"] = verdict.get("summary", "")
    result["agreements"] = [str(a) for a in verdict.get("agreements", []) or []]
    disagreements = []
    for d in verdict.get("disagreements", []) or []:
        if isinstance(d, dict):
            disagreements.append({
                "a_says": d.get("a_says", ""),
                "b_says": d.get("b_says", ""),
                "citations": _cite(labels, d.get("cites")),
            })
    result["disagreements"] = disagreements

    if persist and engine is not None and result["confidence"] >= config.DISCOVERY_CONFIDENCE_FLOOR:
        from forge.graph.discovery import create_edge_from_discovery
        edge = create_edge_from_discovery(engine, {
            "expert_a": name_a, "expert_b": name_b, "topic": topic,
            "relationship": result["relationship"], "confidence": result["confidence"],
            "summary": result["summary"],
            "evidence": [str(c.get("id")) for c in chunks_a + chunks_b if c.get("id") is not None],
        })
        if edge is not None:
            engine.store.save()
            result["edge_id"] = edge.id
    return result


# ----------------------------------------------------------------------
# Judge
# ----------------------------------------------------------------------

async def judge_against_chunks(claim: str, chunks: list[dict]) -> Optional[dict]:
    """Judge *claim* against the given evidence chunks. None if the LLM fails."""
    if not chunks:
        return {"verdict": "insufficient", "confidence": 0.0,
                "explanation": "No evidence found in the knowledge base.",
                "supporting": [], "contradicting": []}
    evidence, labels = _label_chunks("S", chunks)
    verdict = await llm_client.classify_json(
        JUDGE_PROMPT.format(claim=claim, evidence=evidence), max_tokens=800
    )
    if verdict is None:
        return None
    label = str(verdict.get("verdict", "insufficient")).lower()
    if label not in ("supported", "contradicted", "insufficient"):
        label = "insufficient"
    return {
        "verdict": label,
        "confidence": _conf(verdict.get("confidence")),
        "explanation": verdict.get("explanation", ""),
        "supporting": _cite(labels, verdict.get("supporting")),
        "contradicting": _cite(labels, verdict.get("contradicting")),
    }


async def judge_claim(
    claim: str,
    topic: Optional[str] = None,
    expert: Optional[str] = None,
    limit: int = 6,
) -> dict:
    """Retrieve evidence for *claim* (or *topic*) and judge it."""
    try:
        chunks = await retrieval.hybrid_search(topic or claim, limit=limit, expert=expert, strict=True)
    except retrieval.RetrievalUnavailable as exc:
        return {"claim": claim, "verdict": None, "confidence": 0.0,
                "explanation": f"Cannot judge: {exc}", "error": str(exc),
                "supporting": [], "contradicting": [], "evidence": []}
    verdict = await judge_against_chunks(claim, chunks)
    if verdict is None:
        verdict = {"verdict": None, "confidence": 0.0,
                   "explanation": "LLM unavailable or returned no parseable verdict",
                   "error": "llm unavailable",
                   "supporting": [], "contradicting": []}
    return {"claim": claim, **verdict, "evidence": [_public_chunk(c) for c in chunks]}


# ----------------------------------------------------------------------
# Claim-level contradictions between documents
# ----------------------------------------------------------------------

def document_node_name(payload: dict) -> str:
    """Stable, unique graph node name for a document."""
    return f"doc: {payload.get('source') or payload.get('title') or payload.get('document_id')}"


def ensure_document_node(engine, payload: dict):
    """Return the document node for a chunk payload, creating it if needed."""
    return engine.add_entity(
        document_node_name(payload),
        NodeType.document,
        document_id=payload.get("document_id"),
        title=payload.get("title", ""),
        modified_at=payload.get("modified_at"),
        entity=payload.get("creator", ""),
    )


def _existing_conflict(engine, node_a_id: str, node_b_id: str, subject: str,
                       stale: frozenset = frozenset()) -> bool:
    for edge in engine.store.get_edges_for_node(node_a_id):
        if edge.id in stale or edge.edge_type != EdgeType.contradicts or edge.valid_to is not None:
            continue
        if {edge.source_id, edge.target_id} != {node_a_id, node_b_id}:
            continue
        if str(edge.metadata.get("topic", "")).lower() == subject.lower():
            return True
    return False


class ContradictionCheckIncomplete(RuntimeError):
    """The chat model failed, so some passage pairs were never compared.

    ``conflicts`` holds what was found before and between the failures, so
    callers never mistake an outage for "no conflicts".
    """

    def __init__(self, conflicts: list[dict], unchecked: int, total: int):
        super().__init__(f"contradiction check incomplete: {unchecked} of {total} pairs not checked "
                         "(chat model unavailable or unparseable)")
        self.conflicts, self.unchecked, self.total = conflicts, unchecked, total


class _PairUnchecked(Exception):
    """The model gave no usable verdict for one passage pair."""


# Stop calling the model after this many failures in a row (it is down)
_MAX_CONSECUTIVE_FAILURES = 3


async def _check_pairs(engine, pairs: list[tuple[dict, dict]],
                       stale: frozenset = frozenset()) -> list[dict]:
    """Run :func:`_check_pair` over *pairs*, persisting whatever is found.

    Raises :class:`ContradictionCheckIncomplete` if any pair could not be checked.
    """
    conflicts, checked, streak = [], 0, 0
    for a, b in pairs:
        try:
            found = await _check_pair(engine, a, b, stale)
        except _PairUnchecked:
            streak += 1
            if streak >= _MAX_CONSECUTIVE_FAILURES:
                break
            continue
        checked, streak = checked + 1, 0
        if found is not None:
            conflicts.append(found)
    if any(c["new"] for c in conflicts):
        engine.store.save()
    if checked < len(pairs):
        raise ContradictionCheckIncomplete(conflicts, len(pairs) - checked, len(pairs))
    return conflicts


def _spread(pairs: list[tuple[int, int, dict, dict]]) -> list[tuple[dict, dict]]:
    """Order ranked pairs so a capped scan reaches many documents, not one passage.

    Lowest rank sum first, with one pair per pair of documents before any repeat.
    """
    pairs.sort(key=lambda p: (p[0] + p[1], p[0]))
    seen: set[frozenset] = set()
    first: list[tuple[dict, dict]] = []
    rest: list[tuple[dict, dict]] = []
    for i, j, a, b in pairs:
        key = frozenset((a["payload"]["document_id"] or i, b["payload"]["document_id"] or j))
        (rest if key in seen else first).append((a, b))
        seen.add(key)
    return first + rest


async def _check_pair(engine, chunk_a: dict, chunk_b: dict,
                      stale: frozenset = frozenset()) -> Optional[dict]:
    """LLM-check one passage pair; persist and return the conflict if found."""
    pa, pb = chunk_a["payload"], chunk_b["payload"]
    verdict = await llm_client.classify_json(CONFLICT_PROMPT.format(
        title_a=pa.get("title", ""), date_a=pa.get("modified_at") or "unknown",
        text_a=_excerpt(chunk_a["text"]),
        title_b=pb.get("title", ""), date_b=pb.get("modified_at") or "unknown",
        text_b=_excerpt(chunk_b["text"]),
    ), max_tokens=600)
    if not verdict:
        raise _PairUnchecked
    if not verdict.get("conflict"):
        return None
    confidence = _conf(verdict.get("confidence"))
    if confidence < config.DISCOVERY_CONFIDENCE_FLOOR:
        return None

    subject = str(verdict.get("subject", "")).strip() or "unspecified"
    node_a = ensure_document_node(engine, pa)
    node_b = ensure_document_node(engine, pb)
    conflict = {
        "subject": subject,
        "confidence": confidence,
        "explanation": verdict.get("explanation", ""),
        "document_a": {"title": pa.get("title", ""), "source": pa.get("source", ""),
                       "modified_at": pa.get("modified_at"), "claim": verdict.get("claim_1", ""),
                       "chunk_id": chunk_a.get("id")},
        "document_b": {"title": pb.get("title", ""), "source": pb.get("source", ""),
                       "modified_at": pb.get("modified_at"), "claim": verdict.get("claim_2", ""),
                       "chunk_id": chunk_b.get("id")},
        "edge_id": None,
        "new": False,
    }
    if _existing_conflict(engine, node_a.id, node_b.id, subject, stale):
        return conflict

    newer = None
    if pa.get("modified_at") and pb.get("modified_at") and pa["modified_at"] != pb["modified_at"]:
        newer = "a" if pa["modified_at"] > pb["modified_at"] else "b"
    edge = engine.add_edge(
        source_id=node_a.id,
        target_id=node_b.id,
        edge_type=EdgeType.contradicts,
        confidence=confidence,
        source=EdgeSource.auto_discovered,
        evidence=[str(chunk_a.get("id")), str(chunk_b.get("id"))],
        metadata={
            "topic": subject,
            "summary": f"{subject}: \"{conflict['document_a']['claim']}\" vs "
                       f"\"{conflict['document_b']['claim']}\"",
            "claim_a": conflict["document_a"]["claim"],
            "claim_b": conflict["document_b"]["claim"],
            "newer": newer,
            "kind": "claim",
        },
    )
    conflict["edge_id"] = edge.id
    conflict["new"] = True
    return conflict


def _closest(own: list[dict], quoted: list[dict], k: int = 2) -> list[tuple[dict, dict]]:
    """The *k* most similar (new passage, old passage) pairs, by dot product."""
    left = [c for c in own if c.get("vector")]
    right = [c for c in quoted if c.get("vector")]
    if not left or not right:
        return []
    a = np.asarray([c["vector"] for c in left], dtype=np.float32)
    b = np.asarray([c["vector"] for c in right], dtype=np.float32)
    best: list[tuple[float, int, int]] = []
    for start in range(0, len(left), 256):  # in blocks, to bound memory
        scores = (a[start:start + 256] @ b.T).ravel()
        top = np.argpartition(-scores, k - 1)[:k] if scores.size > k else range(scores.size)
        for index in top:
            row, column = divmod(int(index), len(right))
            best.append((-float(scores[index]), start + row, column))
    return [(left[i], right[j]) for _, i, j in sorted(best)[:k]]


def _stale_targets(engine, document_id: str, stale: frozenset) -> list[tuple[str, list]]:
    """(other document, quoted passage ids) for each old conflict still live.

    Reads the graph, which is not thread-safe, so call it on the event loop.
    """
    targets: list[tuple[str, list]] = []
    for edge_id in sorted(stale):
        edge = engine.store.get_edge(edge_id)
        if edge is None or edge.valid_to is not None:
            continue
        nodes = (engine.store.get_node(i) for i in (edge.source_id, edge.target_id))
        other = next((n.metadata.get("document_id") for n in nodes
                      if n is not None and n.metadata.get("document_id") != document_id), None)
        if other:
            targets.append((other, list(edge.evidence)))
    return targets


def _stale_pairs(targets: list[tuple[str, list]], own: list[dict]) -> list[tuple[dict, dict]]:
    """For each old conflict, the other side's passage with the closest new passages.

    The similarity search below is capped, so on its own an edit elsewhere in a
    long document would drop a conflict that still holds.
    """
    pairs: list[tuple[dict, dict]] = []
    for other, evidence in targets:
        theirs = qdrant_client.get_document_chunks(other)
        if theirs and versions.is_superseded(theirs[0]["payload"].get("source", "")):
            continue  # a conflict with an older version or an archived file is version history
        quoted = [c for c in theirs if str(c.get("id")) in evidence] or theirs
        pairs.extend(_closest(own, quoted))
    return pairs


def _body(text: str, title: str) -> str:
    """The passage text without its ``"<title> (<entity>)"`` first line, spacing and case ignored."""
    text = text or ""
    first, newline, rest = text.partition("\n")
    if newline and title and first.startswith(f"{title} ("):
        text = rest
    return " ".join(text.split()).casefold()


async def check_document_contradictions(
    engine,
    document_id: str,
    neighbors: Optional[int] = None,
    max_chunks: Optional[int] = None,
    max_pairs: int = 12,
    min_similarity: float = 0.55,
    stale: frozenset = frozenset(),
) -> list[dict]:
    """Check a document's chunks against similar chunks in other documents.

    Cost is bounded: at most *max_chunks* chunks of the document (default
    ``CONTRADICTION_MAX_CHUNKS``) and *max_pairs* LLM calls.  Pairs below *min_similarity* (cosine) are
    skipped because dissimilar passages rarely talk about the same thing, and so are pairs where either
    file is an older version or in an archive folder (see :mod:`forge.core.versions`).

    Edges in *stale* quote text that has since changed, so a conflict they
    describe is recorded again instead of being treated as already known.
    A vector database outage raises rather than reading as "no conflicts".
    """
    neighbors = neighbors or config.CONTRADICTION_NEIGHBORS
    # Whole documents: fetch and compare in a thread so the server keeps answering.
    every = await asyncio.to_thread(qdrant_client.get_document_chunks, document_id)
    own = every[:config.CONTRADICTION_MAX_CHUNKS if max_chunks is None else max_chunks]
    # An older version or archived file disagreeing with a newer one is history, not a conflict:
    # neither new pairs nor the re-check of its old conflicts are asked about.
    old = bool(every) and versions.is_superseded(every[0]["payload"].get("source", ""))
    if old:
        own = []
    pairs: list[tuple[float, dict, dict]] = []
    targets = [] if old else _stale_targets(engine, document_id, stale)
    recheck = await asyncio.to_thread(_stale_pairs, targets, every)
    seen: set[tuple] = {(a.get("id"), b.get("id")) for a, b in recheck}
    for chunk in own:
        if not chunk.get("vector"):
            continue
        hits = await retrieval.hybrid_search(
            chunk["text"][:500], limit=neighbors, vector=list(chunk["vector"]),
            exclude_document_id=document_id, use_rerank=False, strict=True,
        )
        for hit in hits:
            if float(hit.get("score", 0.0)) < min_similarity:
                continue
            if versions.is_superseded(hit.get("source", "")):
                continue
            key = (chunk["id"], hit.get("id"))
            if key in seen:
                continue
            seen.add(key)
            if _body(chunk["text"], chunk["payload"].get("title", "")) == _body(
                    hit.get("text", ""), hit.get("title", "")):
                continue  # the same passage in another file (a copy or another format) cannot conflict
            other = {"id": hit.get("id"), "text": hit.get("text", ""), "payload": {
                "title": hit.get("title", ""), "source": hit.get("source", ""),
                "creator": hit.get("expert", ""), "document_id": hit.get("document_id"),
                "modified_at": hit.get("modified_at"),
            }}
            pairs.append((float(hit.get("score", 0.0)), chunk, other))

    pairs.sort(key=lambda p: p[0], reverse=True)
    return await _check_pairs(
        engine, recheck + [(chunk, other) for _, chunk, other in pairs[:max_pairs]], stale)


async def scan_contradictions(engine, topic: str, limit: int = 12, max_pairs: int = 10) -> list[dict]:
    """On-demand claim-level contradiction scan across documents for *topic*.

    Raises :class:`forge.core.retrieval.RetrievalUnavailable` if the
    embedding server is down (so callers do not report "no conflicts").
    """
    chunks = await retrieval.hybrid_search(topic, limit=limit, strict=True)
    items = [{"id": c.get("id"), "text": c.get("text", ""), "payload": {
        "title": c.get("title", ""), "source": c.get("source", ""),
        "creator": c.get("expert", ""), "document_id": c.get("document_id"),
        "modified_at": c.get("modified_at"),
    }} for c in chunks]

    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            doc_a, doc_b = a["payload"]["document_id"], b["payload"]["document_id"]
            if doc_a and doc_a == doc_b:
                continue
            pairs.append((i, j, a, b))
    return await _check_pairs(engine, _spread(pairs)[:max_pairs])
