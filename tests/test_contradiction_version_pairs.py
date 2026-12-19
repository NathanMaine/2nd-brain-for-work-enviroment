"""The conflict check leaves out pairs where a file is an older version of something, or archived.

An old version disagreeing with the current one is the version history, not a conflict.
"""
import pytest

from forge import config
from forge.core import qdrant_client, retrieval, versions
from forge.graph import analysis

FILES = [
    "releases/Plan_v1.0.docx", "releases/Plan_v1.1.docx", "releases/Plan_v1.2.docx",
    "notes/Meeting.md", "notes/Register.md", "archive/old/Costs.md",
]


@pytest.fixture(autouse=True)
def registry():
    versions.refresh(FILES)
    yield
    versions.reset()


def _chunk(source: str, text: str = "Cost is $4,000.") -> dict:
    return {"id": "c0", "text": text, "vector": [0.0], "payload": {"title": source, "source": source}}


def _hit(name: str, source: str, text: str, score: float = 0.9) -> dict:
    return {"id": name, "text": text, "score": score, "title": source, "source": source,
            "document_id": f"doc-{name}"}


def _wire(monkeypatch, own_source: str, hits: list[dict]):
    searched: list[str] = []
    judged: list[list] = []

    async def search(query, **kwargs):
        searched.append(query)
        return hits

    async def check_pairs(engine, pairs, stale):
        judged.append(pairs)
        return []

    monkeypatch.setattr(qdrant_client, "get_document_chunks", lambda doc_id: [_chunk(own_source)])
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(analysis, "_check_pairs", check_pairs)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 8)
    return searched, judged


async def _judged_ids(monkeypatch, own_source: str, hits: list[dict]) -> list[str]:
    _, judged = _wire(monkeypatch, own_source, hits)
    await analysis.check_document_contradictions(None, "doc")
    return [b["id"] for _, b in judged[0]]


@pytest.mark.asyncio
async def test_a_current_file_is_not_compared_with_its_older_version(monkeypatch):
    ids = await _judged_ids(monkeypatch, "releases/Plan_v1.2.docx", [
        _hit("old", "releases/Plan_v1.0.docx", "Cost is $3,000.")])
    assert ids == []


@pytest.mark.asyncio
async def test_two_older_versions_are_not_compared_with_each_other(monkeypatch):
    ids = await _judged_ids(monkeypatch, "releases/Plan_v1.0.docx", [
        _hit("other-old", "releases/Plan_v1.1.docx", "Cost is $3,500.")])
    assert ids == []


@pytest.mark.asyncio
async def test_an_archived_file_is_not_compared(monkeypatch):
    ids = await _judged_ids(monkeypatch, "notes/Meeting.md", [
        _hit("archived", "archive/old/Costs.md", "Cost is $1,000.")])
    assert ids == []


@pytest.mark.asyncio
async def test_two_current_files_are_still_compared(monkeypatch):
    ids = await _judged_ids(monkeypatch, "notes/Meeting.md", [
        _hit("register", "notes/Register.md", "Cost is $5,000."),
        _hit("plan", "releases/Plan_v1.2.docx", "Cost is $4,200.")])
    assert sorted(ids) == ["plan", "register"]


@pytest.mark.asyncio
async def test_a_file_that_is_itself_old_is_not_searched_at_all(monkeypatch):
    searched, judged = _wire(monkeypatch, "releases/Plan_v1.0.docx", [
        _hit("register", "notes/Register.md", "Cost is $5,000.")])
    await analysis.check_document_contradictions(None, "doc")
    assert searched == []
    assert judged == [[]]


@pytest.mark.asyncio
async def test_a_note_with_no_version_or_archive_folder_is_compared(monkeypatch):
    ids = await _judged_ids(monkeypatch, "elsewhere/brand-new.md", [
        _hit("plan", "releases/Plan_v1.2.docx", "Cost is $4,200.")])
    assert ids == ["plan"]


@pytest.mark.asyncio
async def test_old_versions_do_not_use_up_the_model_calls(monkeypatch):
    hits = [_hit(f"old-{i}", "releases/Plan_v1.0.docx", f"Cost is ${i}.", 0.99) for i in range(15)]
    hits.append(_hit("register", "notes/Register.md", "Cost is $5,000.", 0.7))
    ids = await _judged_ids(monkeypatch, "notes/Meeting.md", hits)
    assert ids == ["register"]
