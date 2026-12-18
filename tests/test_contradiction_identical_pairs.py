"""The conflict check does not spend model calls on passages that say exactly the same thing."""
import pytest

from forge import config
from forge.core import qdrant_client, retrieval
from forge.graph import analysis


def _chunk(i: int, text: str, title: str = "Plan v1.0.docx") -> dict:
    return {"id": f"c{i}", "text": text, "vector": [float(i)], "payload": {"title": title}}


def _hit(name: str, text: str, score: float = 0.9, title: str = "Plan v1.0.pdf") -> dict:
    return {"id": name, "text": text, "score": score, "title": title, "document_id": "other"}


def _wire(monkeypatch, chunks: list[dict], hits_for):
    judged: list[list] = []

    async def search(query, **kwargs):
        i = round(kwargs["vector"][0])
        return hits_for(i)

    async def check_pairs(engine, pairs, stale):
        judged.append(pairs)
        return []

    monkeypatch.setattr(qdrant_client, "get_document_chunks", lambda doc_id: chunks)
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(analysis, "_check_pairs", check_pairs)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 40)
    return judged


async def _judged_ids(monkeypatch, chunks, hits_for):
    judged = _wire(monkeypatch, chunks, hits_for)
    await analysis.check_document_contradictions(None, "doc")
    return [b["id"] for _, b in judged[0]]


BODY = "Total build cost is $4,180 over 8 weeks."


@pytest.mark.asyncio
async def test_same_body_under_a_different_title_line_is_skipped(monkeypatch):
    chunks = [_chunk(0, f"Plan v1.0.docx (Acme)\n{BODY}")]
    ids = await _judged_ids(monkeypatch, chunks, lambda i: [
        _hit("same", f"Plan v1.0.pdf (Acme)\n{BODY}")])
    assert ids == []


@pytest.mark.asyncio
async def test_spacing_and_case_do_not_hide_a_copy(monkeypatch):
    chunks = [_chunk(0, f"Plan v1.0.docx (Acme)\n{BODY}")]
    ids = await _judged_ids(monkeypatch, chunks, lambda i: [
        _hit("same", "Plan v1.0.pdf (Acme)\n  total BUILD cost  is $4,180\nover 8 weeks.\n")])
    assert ids == []


@pytest.mark.asyncio
async def test_a_changed_figure_is_still_judged(monkeypatch):
    chunks = [_chunk(0, f"Plan v1.0.docx (Acme)\n{BODY}")]
    ids = await _judged_ids(monkeypatch, chunks, lambda i: [
        _hit("changed", "Plan v1.1.docx (Acme)\nTotal build cost is $4,640 over 8 weeks.", 0.97)])
    assert ids == ["changed"]


@pytest.mark.asyncio
async def test_text_without_a_title_line_is_compared_whole(monkeypatch):
    """Only a first line that is the title header is ignored; any other first line is content."""
    chunks = [_chunk(0, f"Budget: $4,180\n{BODY}", title="notes.txt")]
    ids = await _judged_ids(monkeypatch, chunks, lambda i: [
        _hit("other-first-line", f"Budget: $9,410\n{BODY}", title="other.txt")])
    assert ids == ["other-first-line"]


@pytest.mark.asyncio
async def test_a_plain_exact_copy_is_skipped(monkeypatch):
    chunks = [_chunk(0, BODY, title="a.txt")]
    ids = await _judged_ids(monkeypatch, chunks, lambda i: [_hit("copy", BODY, title="b.txt")])
    assert ids == []


@pytest.mark.asyncio
async def test_copies_do_not_use_up_the_twelve_slots(monkeypatch):
    chunks = [_chunk(i, f"Plan v1.0.docx (Acme)\nPassage {i} says the cost is $4,180.") for i in range(10)]

    def hits(i):
        return [_hit(f"copy-{i}", f"Plan v1.0.pdf (Acme)\nPassage {i} says the cost is $4,180.", 1.0),
                _hit(f"diff-{i}", f"Plan v1.1.docx (Acme)\nPassage {i} says the cost is $4,640.", 0.9)]

    ids = await _judged_ids(monkeypatch, chunks, hits)
    assert len(ids) == 10 and all(x.startswith("diff-") for x in ids)
