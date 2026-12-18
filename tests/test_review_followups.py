"""Defects found by the review of the JSON, Excel and batched ingest commits."""
import gc
import json
import re
import tracemalloc
import zipfile
from unittest.mock import AsyncMock

import openpyxl
import pytest

from forge.core import qdrant_client, retrieval
from forge.core.utils import readable_text
from forge.graph import analysis
from forge.ingest import blog_scraper, conversation_miner
from forge.ingest.document_loader import load_document


class _Response:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def _fake_scroll(monkeypatch, total: int, dim: int = 4):
    """A scroll endpoint that pages in id order, unrelated to chunk order."""
    order = sorted(range(total), key=lambda i: (i * 7919) % total)

    def post(path, json=None):
        start = json.get("offset") or 0
        end = start + json["limit"]
        points = [{"id": str(i), "vector": [i + j / 8192 for j in range(dim)],
                   "payload": {"chunk_index": i, "text": f"passage {i}"}}
                  for i in order[start:end]]
        return _Response({"result": {"points": points,
                                     "next_page_offset": end if end < total else None}})

    monkeypatch.setattr(qdrant_client, "_post", post)


def test_every_chunk_of_a_very_long_document_is_read(monkeypatch):
    _fake_scroll(monkeypatch, total=10_300)
    chunks = qdrant_client.get_document_chunks("doc")
    assert [c["payload"]["chunk_index"] for c in chunks] == list(range(10_300))


def test_chunk_vectors_are_held_compactly(monkeypatch):
    _fake_scroll(monkeypatch, total=200, dim=2560)
    tracemalloc.start()
    try:
        chunks = qdrant_client.get_document_chunks("doc")
        gc.collect()
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(chunks) == 200
    assert held / 200 < 30_000


@pytest.mark.asyncio
async def test_recheck_can_search_with_a_fetched_vector(monkeypatch):
    _fake_scroll(monkeypatch, total=3)
    sent = []

    async def search(query, **kwargs):
        sent.append(json.dumps(kwargs["vector"]))
        return []

    monkeypatch.setattr(retrieval, "hybrid_search", search)
    await analysis.check_document_contradictions(None, "doc")
    assert len(sent) == 3


async def _stored(monkeypatch, export: str) -> str:
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(conversation_miner, "ingest_chunks", ingest)
    await conversation_miner.mine_conversation(export, creator="alice", title="t")
    return "\n".join(ingest.call_args.kwargs["chunks"])


@pytest.mark.asyncio
@pytest.mark.parametrize("record, expected", [
    ({"author": "carol", "message": "I approve the change"},
     "author: carol\nmessage: I approve the change"),
    ({"id": 7, "title": "Runbook", "text": "Restart the broker first."},
     "id: 7\ntitle: Runbook\ntext: Restart the broker first."),
])
async def test_records_without_a_role_get_no_invented_speaker(monkeypatch, record, expected):
    assert await _stored(monkeypatch, json.dumps(record)) == expected


@pytest.mark.parametrize("value, expected", [
    ([{"name": "svc-a"}, {"owner": "bob"}], "1.name: svc-a\n2.owner: bob"),
    ([{"name": "svc-a", "owner": "bob"}], "1.name: svc-a\n1.owner: bob"),
    ({"before": {"limit": 5, "unit": "GB"}, "after": {"limit": 9, "unit": "TB"}},
     "before.limit: 5\nbefore.unit: GB\nafter.limit: 9\nafter.unit: TB"),
    ({"tags": ["a", "b"], "body": "line one\nline \"two\""},
     "tags: a\nb\nbody: line one\nline \"two\""),
])
def test_readable_text_keeps_what_belongs_to_what(value, expected):
    assert readable_text(value) == expected


def _rewrite_sheet(path, pattern: str, replacement: str):
    with zipfile.ZipFile(path) as src:
        parts = {name: src.read(name) for name in src.namelist()}
    sheet = "xl/worksheets/sheet1.xml"
    xml, count = re.subn(pattern, replacement, parts[sheet].decode())
    assert count == 1
    parts[sheet] = xml.encode()
    with zipfile.ZipFile(path, "w") as out:
        for name, data in parts.items():
            out.writestr(name, data)


def test_xlsx_with_a_stale_dimension_is_read_in_full(tmp_path):
    path = tmp_path / "stale.xlsx"
    wb = openpyxl.Workbook()
    wb.active.append(["id", "owner"])
    for i in range(50):
        wb.active.append([i, f"person{i}"])
    wb.save(path)
    _rewrite_sheet(path, r'<dimension ref="[^"]+"', '<dimension ref="A1:A3"')
    text = load_document(str(path))["text"]
    assert "id: 49; owner: person49" in text


def test_xlsx_without_a_dimension_keeps_columns_under_a_title_row(tmp_path):
    path = tmp_path / "streamed.xlsx"
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("Tasks")
    ws.append(["Q3 status"])
    ws.append(["item", "owner", "status"])
    ws.append(["ship", "Raj", "open"])
    wb.save(path)
    text = load_document(str(path))["text"]
    assert "ship" in text and "Raj" in text and "open" in text


@pytest.mark.asyncio
async def test_partly_stored_article_is_reported_and_retried(monkeypatch):
    article = {"title": "Post", "text": "word " * 2000}
    monkeypatch.setattr(blog_scraper, "discover_articles",
                        lambda *a, **k: ["https://example.com/post"])
    monkeypatch.setattr(blog_scraper, "extract_article", lambda url: article)
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
    monkeypatch.setattr(blog_scraper, "_seen_hashes", set())
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(blog_scraper, "ingest_chunks", ingest)
    source = {"url": "https://example.com", "creator": "alice"}

    first = await blog_scraper.scrape_blog(source)
    total = len(ingest.call_args.kwargs["chunks"])
    assert total > 1 and first["missing_chunks"] == total - 1

    ingest.return_value = total
    second = await blog_scraper.scrape_blog(source)
    assert second["ingested"] == total and "missing_chunks" not in second
    third = await blog_scraper.scrape_blog(source)
    assert third["skipped"] == 1 and third["ingested"] == 0
