"""Version awareness: tell current documents from ones a newer version replaced.

A knowledge folder keeps every draft: ``Proposal_v1.10.pdf``, ``Proposal_v1.12.docx``,
and an ``archive/superseded/`` folder of old files.  All of them are indexed, so a
search can quote a price from a version that no longer applies.  This module decides
which documents are superseded, from the file path alone (no model call):

* a path with a directory named like an archive folder (``archive``, ``superseded``,
  ``deprecated``, ``obsolete``) is superseded;
* files whose names differ only by a ``v1.2`` style tag (and by dates and extension)
  form a family; every version except the highest in its family is superseded by the
  next higher one.

Documents without a version tag in their name are never detected.  Search results
put superseded documents last (or leave them out when enough current ones match),
and the answer's source list marks them.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import PurePosixPath

import forge.config as config

logger = logging.getLogger(__name__)

ARCHIVE_FOLDERS = frozenset({"superseded", "archive", "archived", "deprecated", "obsolete"})

_VERSION = re.compile(r"(?<![A-Za-z0-9])v(\d{1,9}(?:\.\d{1,9}){0,5})(?![A-Za-z0-9])", re.IGNORECASE)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}|(?<!\d)\d{8}(?!\d)")
_NOISE = re.compile(r"[^a-z0-9]+")

_registry: dict[str, str] | None = None  # older path -> the next higher version's path
_current: frozenset | None = None  # (family, version) of each version that replaced an older one


def _version_key(text: str) -> tuple[int, ...]:
    """``"1.10"`` -> ``(1, 10)``; trailing zeros dropped so ``v2`` equals ``v2.0``."""
    parts = [int(p) for p in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def parse(path: str) -> tuple[str, tuple[int, ...]] | None:
    """The (family, version) of a file path, or ``None`` when its name has no version tag."""
    stem = PurePosixPath(path).stem
    matches = list(_VERSION.finditer(stem))
    if not matches:
        return None
    last = matches[-1]
    rest = stem[:last.start()] + " " + stem[last.end():]
    family = _NOISE.sub("-", _DATE.sub(" ", rest).lower()).strip("-")
    if not family:
        return None
    return family, _version_key(last.group(1))


def find_superseded(paths) -> dict[str, str]:
    """Map each superseded path to the path of the next higher version in its family.

    Archive-folder paths are left out: they are superseded by their folder, and an
    archived file must never replace a live one.
    """
    families: dict[str, dict[tuple[int, ...], list[str]]] = {}
    for path in paths:
        if _in_archive_folder(path):
            continue
        parsed = parse(path)
        if parsed:
            families.setdefault(parsed[0], {}).setdefault(parsed[1], []).append(path)
    superseded: dict[str, str] = {}
    for by_version in families.values():
        ordered = sorted(by_version)
        for lower, higher in zip(ordered, ordered[1:]):
            replacement = min(by_version[higher])
            for path in by_version[lower]:
                superseded[path] = replacement
    return superseded


def refresh(paths) -> None:
    """Recompute the registry from the indexed paths (called after every folder sync)."""
    global _registry, _current
    _registry = find_superseded(paths)
    _current = None


def reset() -> None:
    """Forget the registry so the next lookup reloads it from the manifest."""
    global _registry, _current
    _registry = None
    _current = None


def _load() -> dict[str, str]:
    global _registry
    if _registry is None:
        try:
            with open(config.KNOWLEDGE_MANIFEST, encoding="utf-8") as fh:
                _registry = find_superseded(json.load(fh).get("files", {}))
        except (OSError, ValueError, AttributeError):
            _registry = {}
    return _registry


def is_current_version(path: str) -> bool:
    """Whether *path* is the newest version of a document that exists in several versions.

    A file with no older version beside it is not marked: there is nothing it is newer than.
    Copies of that version in other formats (``.pdf`` next to ``.docx``) count too.
    """
    global _current
    if not path or "://" in path or _in_archive_folder(path):
        return False
    registry = _load()
    if path in registry:
        return False
    if _current is None:
        _current = frozenset(p for p in map(parse, registry.values()) if p)
    parsed = parse(path)
    return bool(parsed) and parsed in _current


def names_a_version(text: str) -> bool:
    """Whether *text* names a version such as ``v1.4``."""
    return bool(_VERSION.search(text or ""))


def _in_archive_folder(path: str) -> bool:
    return any(part.lower() in ARCHIVE_FOLDERS for part in PurePosixPath(path).parts[:-1])


def is_superseded(path: str, query: str = "") -> bool:
    """Whether *path* was replaced by a newer version (or sits in an archive folder).

    A question that names the document's own version (``"what did v1.4 say"``)
    is asking for that version, so it is not treated as superseded for that question.
    """
    if not path or "://" in path:  # web addresses are not knowledge-folder paths
        return False
    if not (_in_archive_folder(path) or path in _load()):
        return False
    parsed = parse(path)
    if parsed and query:
        asked = {_version_key(m.group(1)) for m in _VERSION.finditer(query)}
        if parsed[1] in asked:
            return False
    return True
