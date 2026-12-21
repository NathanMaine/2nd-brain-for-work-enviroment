"""Knowledge folder sync -- incremental ingestion of a mounted folder.

The folder is typically a OneDrive / SharePoint library synced to the Mac
and bind-mounted read-only into the container.  Each run:

1. Scans supported files (skipping hidden files, ``node_modules`` folders,
   Office lock files ``~$*`` and empty files, which include OneDrive
   online-only placeholders).
2. Re-ingests files whose size/mtime changed *and* whose content hash
   changed: old chunks are deleted by ``document_id``, new chunks upserted.
3. Removes chunks for files that disappeared and expires their graph edges.
4. Keeps the graph in step: an entity node per folder (see
   :func:`entity_for`), a document node per file, ``entity --covers-->
   document`` edges.
5. Optionally runs the claim-level contradiction check on every new or
   changed document.

State lives in a JSON manifest (``KNOWLEDGE_MANIFEST``).
"""
import asyncio
import hashlib
import json
import logging
import os
from datetime import datetime, UTC
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import forge.config as config
from forge.core import qdrant_client, versions
from forge.graph.models import EdgeSource, EdgeType, NodeType
from forge.ingest.chunker import chunk_text
from forge.ingest.document_loader import LOADERS, load_document
from forge.ingest.pii_scrubber import redact
from forge.ingest.upserter import document_id_for, ingest_chunks

logger = logging.getLogger(__name__)

# Top-level folder name -> node type of the entity named by the next level
ENTITY_FOLDERS: dict[str, NodeType] = {
    "projects": NodeType.project,
    "people": NodeType.expert,
    "teams": NodeType.team,
    "systems": NodeType.system,
    "customers": NodeType.customer,
    "products": NodeType.product,
    "decisions": NodeType.decision,
}

_lock = asyncio.Lock()
_last_summary: dict = {}


def entity_for(rel_path: str) -> tuple[str, NodeType]:
    """Map a path relative to the knowledge root to ``(entity name, node type)``.

    ``projects/alpha/x.md`` -> ``("alpha", project)``;
    ``people/sample-person.md`` -> ``("sample-person", expert)``;
    ``decisions/2026-05-01-x.md`` -> ``("decisions", decision)``;
    ``misc/notes.md`` -> ``("misc", concept)``; ``readme.md`` -> ``("general", concept)``.
    """
    parts = PurePosixPath(rel_path).parts
    if len(parts) <= 1:
        return "general", NodeType.concept
    top = parts[0]
    node_type = ENTITY_FOLDERS.get(top.lower())
    if node_type is None:
        return top, NodeType.concept
    if node_type == NodeType.decision:
        return "decisions", NodeType.decision
    if len(parts) >= 3:
        return parts[1], node_type
    return Path(parts[1]).stem, node_type


def _skip(name: str) -> bool:
    return name.startswith(".") or name.startswith("~$")


def scan_folder(root: str, failed: set | None = None) -> dict[str, dict]:
    """Return ``{relative_posix_path: {size, mtime}}`` for supported files.

    Relative paths of directories and files that could not be read are added to
    *failed* (the root itself is ``""``): their absence does not mean deletion.
    """
    found: dict[str, dict] = {}
    root_path = Path(root)
    failed = set() if failed is None else failed

    def _walk_error(exc: OSError) -> None:
        rel = Path(exc.filename or root_path).relative_to(root_path).as_posix()
        failed.add("" if rel == "." else rel)

    for dirpath, dirnames, filenames in os.walk(root_path, onerror=_walk_error,
                                                followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not _skip(d) and d != "node_modules")
        for name in sorted(filenames):
            if _skip(name) or Path(name).suffix.lower() not in LOADERS:
                continue
            full = Path(dirpath) / name
            try:
                st = full.stat()
            except OSError:
                failed.add(full.relative_to(root_path).as_posix())
                continue
            if st.st_size == 0:
                continue  # empty file or cloud-only placeholder
            rel = full.relative_to(root_path).as_posix()
            found[rel] = {"size": st.st_size, "mtime": st.st_mtime}
    return found


def _load_manifest(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        logger.warning("Knowledge manifest %s unreadable; starting fresh", path)
    return {"files": {}}


def _save_manifest(path: str, manifest: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _link_document(engine, entity: str, node_type: NodeType, payload: dict) -> None:
    from forge.graph.analysis import ensure_document_node

    entity_node = engine.add_entity(entity, node_type)
    doc_node = ensure_document_node(engine, payload)
    for edge in engine.store.get_edges_for_node(entity_node.id):
        if (edge.edge_type == EdgeType.covers and edge.target_id == doc_node.id
                and edge.valid_to is None):
            return
    engine.add_edge(
        source_id=entity_node.id,
        target_id=doc_node.id,
        edge_type=EdgeType.covers,
        source=EdgeSource.mined,
        metadata={"topic": payload.get("title", "")},
    )


def _detected_contradictions(engine, rel: str) -> list[str]:
    """Ids of the active, automatically detected contradictions of a document."""
    from forge.graph.analysis import document_node_name

    node = engine.store.get_node_by_name(document_node_name({"source": rel}))
    if node is None:
        return []
    return [
        e.id for e in engine.store.get_edges_for_node(node.id)
        if e.valid_to is None and e.source == EdgeSource.auto_discovered
        and e.edge_type in (EdgeType.contradicts, EdgeType.incompatible_with)
    ]


# A chat model that fails this many documents in a row is down
_MAX_FAILED_DOCUMENTS = 3


def _pending(files: dict) -> list[tuple[str, dict]]:
    """Documents whose contradiction check is outstanding, fewest failures first.

    Fewest failures first, so documents that always fail cannot starve the rest.
    """
    return sorted(
        ((rel, entry) for rel, entry in files.items()
         if entry.get("sha256") and (entry.get("check_pending") or entry.get("stale_edges"))),
        key=lambda item: (item[1].get("check_failures", 0), item[0]))


async def _check_one(engine, rel: str, entry: dict, summary: dict) -> tuple[bool, bool]:
    """Check one document. Returns (every comparison failed, an old contradiction was expired).

    Contradictions that quote old text stay until a check of the new text
    completes, so an outage never silently removes one.
    """
    from forge.graph.analysis import ContradictionCheckIncomplete, check_document_contradictions

    stale = frozenset(entry.get("stale_edges", []))
    try:
        summary["contradictions"].extend(await check_document_contradictions(
            engine, entry.get("document_id") or document_id_for(f"knowledge:{rel}"), stale=stale))
    except ContradictionCheckIncomplete as exc:
        entry["check_failures"] = entry.get("check_failures", 0) + 1
        summary["contradictions"].extend(exc.conflicts)
        summary["errors"].append({"path": rel, "error": str(exc)})
        return exc.unchecked == exc.total, False
    except Exception as exc:
        entry["check_failures"] = entry.get("check_failures", 0) + 1
        logger.exception("Contradiction check failed for %s", rel)
        summary["errors"].append({"path": rel, "error": f"contradiction check: {exc}"})
        return True, False
    expired = False
    for edge_id in stale.intersection(_detected_contradictions(engine, rel)):
        engine.store.expire_edge(edge_id)
        expired = True
    entry.pop("stale_edges", None)
    entry.pop("check_pending", None)
    entry.pop("check_failures", None)
    return False, expired


def _persist(engine, manifest: dict, manifest_path: str, expired: bool) -> None:
    """Save the graph, then the manifest, so a check is only recorded as done once its result is stored."""
    if expired:
        engine.force_reload()  # drop the expired edges from the in-memory graph
    engine.store.save()
    _save_manifest(manifest_path, manifest)


async def _recheck(engine, manifest: dict, manifest_path: str, summary: dict) -> None:
    """Check new and changed documents, and those still waiting from earlier runs, saving after each."""
    failures = 0
    pending = _pending(manifest["files"])
    for done, (rel, entry) in enumerate(pending):
        if failures >= _MAX_FAILED_DOCUMENTS:
            summary["errors"].append({"path": summary["root"], "error": (
                f"contradiction checks keep failing; {len(pending) - done} documents "
                "are left to check on a later sync")})
            break
        everything_failed, expired = await _check_one(engine, rel, entry, summary)
        failures = failures + 1 if everything_failed else 0
        _persist(engine, manifest, manifest_path, expired)


# State of the background checker, reported by the folder status endpoint
_checks: dict[str, Any] = {}
_check_task: Optional["asyncio.Task"] = None


def _reset_checks() -> None:
    """Forget the checker's state (tests, and a fresh process)."""
    global _check_task, _lock
    _lock = asyncio.Lock()  # a lock is bound to the event loop it is first contended on
    _checks.clear()
    _checks.update(running=False, checked=0, failed=0, contradictions=0, last_error=None)
    _check_task = None


_reset_checks()


def checks_state() -> dict:
    """What the background contradiction checker has done in this process."""
    return dict(_checks)


async def wait_for_checks() -> None:
    """Wait until the background checker has finished (it stops when nothing is pending or checks keep failing)."""
    task = _check_task
    if task is not None:
        await task


def _ensure_checker(engine, manifest_path: str) -> None:
    """Start the background checker unless one is already running."""
    global _check_task
    if _check_task is None or _check_task.done():
        _checks["running"] = True  # visible at once, not only when the worker first gets a turn
        _check_task = asyncio.get_running_loop().create_task(_background_checks(engine, manifest_path))


async def _background_checks(engine, manifest_path: str) -> None:
    """Check pending documents one at a time, holding the sync lock only while one is checked.

    The manifest is read afresh before each document, so files that a sync added, changed or removed
    in between are seen, and progress is saved after each document, so a restart loses at most one.
    A chat model that fails three documents in a row is down: stop, and the next sync tries again.
    Each version of a document is tried once per run (a failed one stays pending for the next sync), so
    a document that keeps failing cannot keep the worker busy for ever; one that a sync re-ingested in
    the meantime has a new hash and is checked again.
    """
    failures = 0
    tried: dict[str, Any] = {}  # path -> content hash it was tried at
    _checks.update(running=True, checked=0, failed=0, contradictions=0, last_error=None)
    try:
        while True:
            async with _lock:
                manifest = _load_manifest(manifest_path)
                pending = [item for item in _pending(manifest["files"]) if tried.get(item[0], "") != item[1].get("sha256")]
                if not pending:
                    return
                if failures >= _MAX_FAILED_DOCUMENTS:
                    _checks["last_error"] = (f"contradiction checks keep failing; {len(pending)} documents "
                                             "are left to check on a later sync")
                    logger.error(_checks["last_error"])
                    return
                rel, entry = pending[0]
                tried[rel] = entry.get("sha256")
                scratch: dict[str, Any] = {"contradictions": [], "errors": []}
                everything_failed, expired = await _check_one(engine, rel, entry, scratch)
                _persist(engine, manifest, manifest_path, expired)
            failures = failures + 1 if everything_failed else 0
            _checks["checked" if not scratch["errors"] else "failed"] += 1
            _checks["contradictions"] += len(scratch["contradictions"])
            if scratch["errors"]:
                _checks["last_error"] = scratch["errors"][-1]["error"]
            await asyncio.sleep(0)  # let the event loop (and a waiting sync) in between documents
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # the worker must never die silently
        logger.exception("Background contradiction checks stopped")
        _checks["last_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _checks["running"] = False


def _retire_document(engine, rel: str) -> None:
    """Expire all active edges of a removed document's node."""
    from forge.graph.analysis import document_node_name

    node = engine.store.get_node_by_name(document_node_name({"source": rel}))
    if node is None:
        return
    for edge in engine.store.get_edges_for_node(node.id):
        if edge.valid_to is None:
            engine.store.expire_edge(edge.id)


def _link_versions(engine, paths: list[str]) -> bool:
    """Make the graph's ``supersedes`` edges match the versions among *paths*.

    A newer version's document node points at the one it replaced.  Edges that
    no longer hold (the newer file was removed or renamed) are expired.  Returns
    True when an edge was expired, so the caller can reload the in-memory graph.
    """
    from forge.graph.analysis import document_node_name

    def name_of(rel: str) -> str:
        return document_node_name({"source": rel})

    wanted = {(name_of(old), name_of(new)) for old, new in versions.find_superseded(paths).items()}
    store = engine.store
    names = dict(zip(store.nodes_df["id"], store.nodes_df["name"]))
    ids = {name: node_id for node_id, name in names.items()}
    edges = store.edges_df
    # Only the links this function makes: mined, between document nodes.  A
    # supersedes edge added by hand through the API or MCP is left alone.
    active = edges[(edges["edge_type"] == EdgeType.supersedes.value) & edges["valid_to"].isna()
                   & (edges["source"] == EdgeSource.mined.value)]
    active = active[[str(names.get(t, "")).startswith("doc: ") and str(names.get(s, "")).startswith("doc: ")
                     for t, s in zip(active["target_id"], active["source_id"])]]

    held: set[tuple[str, str]] = set()
    expired = False
    for row in active.itertuples():
        pair = (names.get(row.target_id), names.get(row.source_id))
        if pair in wanted and pair not in held:
            held.add(pair)
        else:
            store.expire_edge(row.id)
            expired = True
    for old_name, new_name in sorted(wanted - held):
        if old_name in ids and new_name in ids:
            engine.add_edge(source_id=ids[new_name], target_id=ids[old_name],
                            edge_type=EdgeType.supersedes, source=EdgeSource.mined)
    return expired


def _refresh_document_dates(engine, files: dict) -> None:
    """Make each document node's ``modified_at`` match its file's, so the timeline can date by it."""
    from forge.graph.analysis import document_node_name

    nodes = engine.store.nodes_df
    ids = dict(zip(nodes["name"], nodes["id"]))
    for rel, entry in files.items():
        modified = entry.get("modified_at")
        node_id = ids.get(document_node_name({"source": rel}))
        if not modified or node_id is None:
            continue
        node = engine.store.get_node(node_id)
        if node is not None and node.metadata.get("modified_at") != modified:
            engine.store.set_node_metadata(node_id, modified_at=modified)


def _read_chunks(path: Path, rel: str, entity: str) -> tuple[str, list[str]]:
    """Load, scrub and chunk one file (blocking: run in a thread)."""
    doc = load_document(str(path))
    text = doc.get("text", "")
    title = doc.get("title") or Path(rel).stem
    text, _ = redact(text)
    title, _ = redact(title)
    header = f"{title} ({entity})\n"
    return title, [header + c for c in chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)]


async def _delete_chunks(document_id: str) -> bool:
    return await asyncio.to_thread(qdrant_client.delete_by_document, document_id)


async def _ingest_file(root: Path, rel: str, stat: dict) -> dict:
    """Load, chunk, embed and upsert one file. Returns manifest entry fields."""
    entity, node_type = entity_for(rel)
    title, chunks = await asyncio.to_thread(_read_chunks, root / rel, rel, entity)
    doc_id = document_id_for(f"knowledge:{rel}")

    # Adding new chunks while old ones remain would leave both versions searchable
    if not await _delete_chunks(doc_id):
        raise RuntimeError("could not remove the old chunks from Qdrant; will retry")
    payload = {
        "entity_type": node_type.value,
        "modified_at": _iso(stat["mtime"]),
        "path": rel,
    }
    upserted = 0
    if chunks:
        upserted = await ingest_chunks(
            chunks=chunks, creator=entity, title=title, source=rel,
            source_type="knowledge", document_id=doc_id, extra_payload=payload,
        )
    return {
        "document_id": doc_id, "entity": entity, "entity_type": node_type.value,
        "title": title, "chunks": len(chunks), "upserted": upserted,
        "modified_at": payload["modified_at"],
    }


async def _ingest_changes(engine, root_path: Path, current: dict, files: dict, summary: dict,
                          check_contradictions: bool) -> None:
    """Ingest every new or changed file in *current* (path -> stat), updating *files* and *summary*."""
    for rel, stat in current.items():
        prev = files.get(rel)
        if prev and prev.get("size") == stat["size"] and prev.get("mtime") == stat["mtime"]:
            summary["unchanged"] += 1
            continue
        try:
            digest = await asyncio.to_thread(_sha256, root_path / rel)
        except OSError as exc:
            summary["errors"].append({"path": rel, "error": f"unreadable: {exc}"})
            continue
        if prev and prev.get("sha256") == digest:
            prev.update(size=stat["size"], mtime=stat["mtime"])
            summary["unchanged"] += 1
            continue
        try:
            entry = await _ingest_file(root_path, rel, stat)
        except Exception as exc:  # one bad file must not stop the sync
            logger.exception("Failed to ingest %s", rel)
            summary["errors"].append({"path": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if prev:
            stale = set(prev.get("stale_edges", [])) | set(_detected_contradictions(engine, rel))
            if stale:
                entry["stale_edges"] = sorted(stale)
        if entry["upserted"] < entry["chunks"]:
            summary["errors"].append({"path": rel, "error": (
                f"embedding or Qdrant upsert failed ({entry['upserted']}/{entry['chunks']} "
                "chunks stored); will retry on the next sync")})
            # Keep an entry with no fingerprint: it forces a retry, and lets a
            # later deletion of the file remove the chunks that did get stored.
            files[rel] = {**(prev or {}), **entry, "sha256": None, "size": None, "mtime": None}
            continue

        _link_document(engine, entry["entity"], NodeType(entry["entity_type"]), {
            "source": rel, "title": entry["title"], "document_id": entry["document_id"],
            "modified_at": entry["modified_at"], "creator": entry["entity"],
        })
        if check_contradictions or (prev or {}).get("check_pending"):
            entry["check_pending"] = True  # cleared once a check completes
        files[rel] = {**entry, "sha256": digest, "size": stat["size"], "mtime": stat["mtime"]}
        summary["updated" if prev else "added"] += 1
        summary["chunks"] += entry["upserted"]


async def _remove_deleted(engine, root: str, current: dict, files: dict, failed: set[str],
                          summary: dict) -> None:
    """Drop the chunks and graph links of indexed files that are no longer in the folder."""
    gone = sorted(
        rel for rel in set(files) - set(current)
        if not any(f == "" or rel == f or rel.startswith(f + "/") for f in failed)
    )
    # An empty folder is far more often an unmounted share or a wrong path
    # than someone deleting everything.
    if gone and not current:
        summary["errors"].append({"path": root, "error": (
            f"knowledge folder is empty but {len(files)} files are indexed; nothing was "
            "removed. If this is intended, add any supported file and sync again.")})
        gone = []
    for rel in gone:
        doc_id = files[rel].get("document_id") or document_id_for(f"knowledge:{rel}")
        if not await _delete_chunks(doc_id):
            summary["errors"].append({"path": rel, "error": (
                "could not remove its chunks from Qdrant; will retry on the next sync")})
            continue
        _retire_document(engine, rel)
        del files[rel]
        summary["deleted"] += 1


def _refresh_links_and_dates(engine, files: dict, summary: dict) -> bool:
    """Rebuild the version links and document dates; True when version edges expired."""
    expired = False
    try:
        expired = _link_versions(engine, list(files))  # on the loop thread, like every graph write here
    except Exception as exc:  # version links are best effort; never lose the manifest over them
        logger.exception("Could not update version links")
        summary["errors"].append({"path": "version links", "error": f"{type(exc).__name__}: {exc}"})
    versions.refresh(files)
    try:
        _refresh_document_dates(engine, files)
    except Exception as exc:  # the timeline dates are best effort; never lose the manifest over them
        logger.exception("Could not refresh document dates")
        summary["errors"].append({"path": "document dates", "error": f"{type(exc).__name__}: {exc}"})
    return expired


async def sync_folder(
    engine,
    root: str | None = None,
    manifest_path: str | None = None,
    check_contradictions: bool | None = None,
    background_checks: bool | None = None,
) -> dict:
    """Run one incremental sync of the knowledge folder. Safe to call concurrently.

    Contradiction checks make up to a dozen model calls per document, so with *background_checks*
    (default ``CONTRADICTION_CHECK_BACKGROUND``) the sync returns after ingesting and a worker checks
    the pending documents afterwards (see :func:`_background_checks`).  Without it they run inside
    the sync and their results are in the returned summary.
    """
    global _last_summary
    root = root or config.KNOWLEDGE_DIR
    manifest_path = manifest_path or config.KNOWLEDGE_MANIFEST
    if check_contradictions is None:
        check_contradictions = config.CONTRADICTION_CHECK_ON_INGEST
    if background_checks is None:
        background_checks = config.CONTRADICTION_CHECK_BACKGROUND

    summary: dict[str, Any] = {
        "root": root, "started_at": datetime.now(UTC).isoformat(),
        "scanned": 0, "added": 0, "updated": 0, "unchanged": 0, "deleted": 0,
        "chunks": 0, "errors": [], "contradictions": [],
    }
    if not os.path.isdir(root):
        summary["errors"].append({"path": root, "error": "knowledge folder not found or not mounted"})
        _last_summary = summary
        return summary

    async with _lock:
        manifest = _load_manifest(manifest_path)
        files = manifest["files"]
        failed: set[str] = set()
        current = await asyncio.to_thread(scan_folder, root, failed)
        summary["scanned"] = len(current)
        for path in sorted(failed):
            summary["errors"].append({"path": path or root, "error": (
                "could not be read; nothing under it will be removed from the index")})
        await _ingest_changes(engine, Path(root), current, files, summary, check_contradictions)
        await _remove_deleted(engine, root, current, files, failed, summary)
        expired = _refresh_links_and_dates(engine, files, summary)
        if summary["deleted"] or expired:
            engine.force_reload()  # drop the expired edges from the in-memory graph

        manifest["last_sync"] = summary["started_at"]
        _save_manifest(manifest_path, manifest)
        engine.store.save()

        if check_contradictions:
            if background_checks:
                summary["checks"] = {"background": True, "pending": len(_pending(files))}
            else:
                await _recheck(engine, manifest, manifest_path, summary)

    if check_contradictions and background_checks:
        _ensure_checker(engine, manifest_path)
    summary["finished_at"] = datetime.now(UTC).isoformat()
    _last_summary = summary
    if summary["added"] or summary["updated"] or summary["deleted"]:
        from forge.api.routes.events import publish_event
        publish_event("ingest_complete", {
            "type": "folder", "added": summary["added"], "updated": summary["updated"],
            "deleted": summary["deleted"], "contradictions": len(summary["contradictions"]),
        })
    logger.info(
        "Knowledge sync: %d scanned, %d added, %d updated, %d deleted, %d errors, %d contradictions",
        summary["scanned"], summary["added"], summary["updated"], summary["deleted"],
        len(summary["errors"]), len(summary["contradictions"]),
    )
    return summary


def last_summary() -> dict:
    """Summary of the most recent sync in this process (empty if none yet)."""
    return dict(_last_summary)
