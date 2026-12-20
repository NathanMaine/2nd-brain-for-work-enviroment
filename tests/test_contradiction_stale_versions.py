"""Re-checks of old conflicts leave out old versions and archived files, like the first check does.

When a document is edited, the conflicts it already had are asked about again. A conflict with an
older version of a file, or with an archived file, is version history, so it is not asked again
and is not recorded anew; it is retired with the other old conflicts of that document.
"""
import pytest

from forge import config
from forge.core import qdrant_client, retrieval, versions
from forge.graph import analysis

FILES = ["releases/Plan_v1.0.docx", "releases/Plan_v1.2.docx", "notes/Meeting.md", "notes/Register.md",
         "archive/old/Costs.md"]


@pytest.fixture(autouse=True)
def registry():
    versions.refresh(FILES)
    yield
    versions.reset()


def _chunk(chunk_id: str, source: str) -> dict:
    return {"id": chunk_id, "text": f"Cost is in {source}.", "vector": [1.0, 0.0],
            "payload": {"title": source, "source": source}}


def _wire(monkeypatch, own_source: str, other_source: str):
    """A document with one old conflict against *other_source*; returns the pairs sent to the model."""
    judged: list[list] = []
    chunks = {"doc": [_chunk("own", own_source)], "other": [_chunk("theirs", other_source)]}

    async def search(query, **kwargs):
        return []

    async def check_pairs(engine, pairs, stale):
        judged.append(pairs)
        return []

    monkeypatch.setattr(qdrant_client, "get_document_chunks", lambda doc_id: chunks[doc_id])
    monkeypatch.setattr(analysis, "_stale_targets", lambda *a: [("other", ["theirs"])])
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(analysis, "_check_pairs", check_pairs)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 8)
    return judged


async def _rechecked(monkeypatch, own_source: str, other_source: str) -> list[tuple]:
    judged = _wire(monkeypatch, own_source, other_source)
    await analysis.check_document_contradictions(None, "doc", stale=frozenset({"edge-1"}))
    return [(a["id"], b["id"]) for a, b in judged[0]]


@pytest.mark.asyncio
async def test_an_old_conflict_with_two_current_files_is_asked_again(monkeypatch):
    assert await _rechecked(monkeypatch, "notes/Meeting.md", "notes/Register.md") == [("own", "theirs")]


@pytest.mark.asyncio
async def test_an_old_conflict_with_an_older_version_is_not_asked_again(monkeypatch):
    assert await _rechecked(monkeypatch, "releases/Plan_v1.2.docx", "releases/Plan_v1.0.docx") == []


@pytest.mark.asyncio
async def test_an_old_conflict_with_an_archived_file_is_not_asked_again(monkeypatch):
    assert await _rechecked(monkeypatch, "notes/Meeting.md", "archive/old/Costs.md") == []


@pytest.mark.asyncio
async def test_a_document_that_is_itself_old_does_not_ask_about_its_old_conflicts(monkeypatch):
    assert await _rechecked(monkeypatch, "releases/Plan_v1.0.docx", "notes/Register.md") == []


@pytest.mark.asyncio
async def test_an_old_conflict_between_two_old_files_is_not_asked_again(monkeypatch):
    assert await _rechecked(monkeypatch, "archive/old/Costs.md", "releases/Plan_v1.0.docx") == []
