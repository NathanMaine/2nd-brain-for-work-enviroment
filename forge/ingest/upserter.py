"""Batch upserter -- embeds chunks (Qwen3-Embedding) and upserts to Qdrant.

Uses :func:`forge.core.embeddings.get_embeddings_batch` for efficient
batched embedding instead of one-at-a-time calls.
"""
import asyncio
import hashlib
import logging
import uuid

from forge.core import embeddings, qdrant_client
from forge.core.utils import now_iso

logger = logging.getLogger(__name__)

# Chunks embedded and stored together, so only one round of vectors is in memory
_ROUND = 100
_MAX_FAILED_ROUNDS = 3


async def ingest_chunks(
    chunks: list[str],
    creator: str,
    title: str,
    source: str,
    source_type: str = "document",
    document_id: str | None = None,
    extra_payload: dict | None = None,
) -> int:
    """Batch embed chunks and upsert to Qdrant, a round at a time.

    Parameters
    ----------
    chunks:
        Text chunks to ingest.
    creator:
        Expert/creator name for these chunks.
    title:
        Document or content title.
    source:
        Source URL or file path.
    source_type:
        Type of source (default ``"document"``).
    document_id:
        Stable id shared by all chunks of one document (defaults to a hash
        of *source*), used to replace or delete a document's chunks.
    extra_payload:
        Additional payload fields stored on every chunk.

    Returns
    -------
    int
        Number of chunks successfully upserted.  Less than ``len(chunks)`` means
        some were not stored.
    """
    if not chunks:
        return 0

    timestamp = now_iso()
    doc_id = document_id or document_id_for(source or title)
    upserted = failed_rounds = 0

    for start in range(0, len(chunks), _ROUND):
        batch = chunks[start:start + _ROUND]
        vecs = await embeddings.get_embeddings_batch(batch)

        # Build points, skipping any with failed embeddings
        points: list[dict] = []
        for i, (text, vec) in enumerate(zip(batch, vecs), start):
            if vec is None:
                logger.warning("Skipping chunk %d -- embedding is None", i)
                continue
            points.append({
                "id": str(uuid.uuid4()),
                "vector": vec,
                "payload": {
                    "text": text,
                    "creator": creator,
                    "title": title,
                    "source": source,
                    "source_type": source_type,
                    "chunk_index": i,
                    "ingested_at": timestamp,
                    "document_id": doc_id,
                    **(extra_payload or {}),
                },
            })

        stored = await asyncio.to_thread(qdrant_client.upsert_points, points) if points else 0
        upserted += stored
        # One bad round is skipped; a run of them means a server is down
        failed_rounds = 0 if stored else failed_rounds + 1
        if failed_rounds >= _MAX_FAILED_ROUNDS:
            logger.error("Stopping ingest of %r: %d rounds in a row stored nothing", title,
                         failed_rounds)
            break

    logger.info(
        "Upserted %d/%d chunks for %r (%s)",
        upserted, len(chunks), creator, title,
    )
    return upserted


def document_id_for(source: str) -> str:
    """Stable document id derived from its source path/URL.

    Not a security use: it only names a document. The ids are stored in Qdrant and in the sync
    manifest, so the algorithm must not change; a different one would give every existing note and
    file a new id and leave its old chunks behind (tests pin the exact values).
    """
    return hashlib.sha1(f"doc:{source}".encode(), usedforsecurity=False).hexdigest()[:32]
