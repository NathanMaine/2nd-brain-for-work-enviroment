"""Notes -- knowledge added directly (API / MCP) rather than from the folder.

Each note is written as Markdown under ``DATA_DIR/notes/<entity>/`` (so it
survives a Qdrant rebuild and can be re-ingested), embedded into Qdrant,
linked into the graph (entity --covers--> document), and optionally checked
for contradictions against existing knowledge.
"""
import logging
import os
import re
from datetime import datetime, timezone
from typing import Optional

import forge.config as config
from forge.graph.models import NodeType
from forge.ingest.chunker import chunk_text
from forge.ingest.pii_scrubber import redact
from forge.ingest.upserter import document_id_for, ingest_chunks

logger = logging.getLogger(__name__)


def _slug(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "note"


async def add_note(
    engine,
    text: str,
    entity: str,
    entity_type: str = "concept",
    title: Optional[str] = None,
    check_contradictions: Optional[bool] = None,
) -> dict:
    """Store a note about *entity*; returns ids, chunk count and any conflicts."""
    from forge.graph.analysis import ContradictionCheckIncomplete, check_document_contradictions

    text = (text or "").strip()
    if not text:
        raise ValueError("note text is empty")
    node_type = NodeType(entity_type)
    now = datetime.now(timezone.utc)
    title = title or text.splitlines()[0]
    title = redact(title)[0][:120]

    rel = f"notes/{_slug(entity)}/{now.strftime('%Y%m%dT%H%M%S')}-{_slug(title)}.md"
    path = os.path.join(config.DATA_DIR, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"---\nentity: {entity}\nentity_type: {node_type.value}\n"
                 f"title: {title}\ncreated: {now.isoformat()}\n---\n\n{text}\n")

    body, pii = redact(text)
    header = f"{title} ({entity})\n"
    chunks = [header + c for c in chunk_text(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP)]
    doc_id = document_id_for(f"note:{rel}")
    upserted = await ingest_chunks(
        chunks=chunks, creator=entity, title=title, source=rel, source_type="note",
        document_id=doc_id,
        extra_payload={"entity_type": node_type.value, "modified_at": now.isoformat(), "path": rel},
    )
    if chunks and upserted == 0:
        return {"stored": False, "path": rel, "error": "embedding or Qdrant upsert failed"}

    from forge.ingest.folder_sync import _link_document
    _link_document(engine, entity, node_type, {
        "source": rel, "title": title, "document_id": doc_id,
        "modified_at": now.isoformat(), "creator": entity,
    })
    engine.store.save()

    if check_contradictions is None:
        check_contradictions = config.CONTRADICTION_CHECK_ON_INGEST
    conflicts, incomplete = [], False
    if check_contradictions:
        try:
            conflicts = await check_document_contradictions(engine, doc_id)
        except ContradictionCheckIncomplete as exc:
            conflicts, incomplete = exc.conflicts, True
            logger.warning("Note %s: %s", rel, exc)
        except Exception:
            incomplete = True
            logger.exception("Contradiction check failed for note %s", rel)

    from forge.api.routes.events import publish_event
    publish_event("ingest_complete", {"type": "note", "entity": entity, "chunks": upserted,
                                      "contradictions": len(conflicts)})

    missing = len(chunks) - upserted
    return {
        **({"missing_chunks": missing} if missing else {}),
        "stored": True, "path": rel, "document_id": doc_id, "entity": entity,
        "entity_type": node_type.value, "chunks": upserted, "pii_scrubbed": pii,
        "contradictions": conflicts, "incomplete": incomplete,
    }
