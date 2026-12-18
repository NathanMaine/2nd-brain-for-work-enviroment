"""Regression tests for the ingestion findings of the codebase audit (#16-#23)."""
import asyncio
import os
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import forge.config as config
from forge.core import llm_client
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource, EdgeType
from forge.graph.store import GraphStore
from forge.ingest import blog_scraper, folder_sync, notes
from forge.ingest.document_loader import load_docx
from tests.fakes import FakeQdrant

EMAIL = "jane.doe@example.com"
PHONE = "555-867-5309"


@pytest.fixture
def client():
    """The API without its startup work (no graph, scheduler or model servers)."""
    from forge.api.main import app

    return TestClient(app)


@pytest.fixture
def qdrant(monkeypatch):
    return FakeQdrant().install(monkeypatch)


@pytest.fixture
def engine(tmp_path):
    return GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))


@pytest.fixture
def kb(tmp_path, monkeypatch):
    root = tmp_path / "Knowledge"
    (root / "projects" / "alpha").mkdir(parents=True)
    (root / "projects" / "beta").mkdir(parents=True)
    (root / "projects" / "alpha" / "plan.md").write_text("Alpha cutover is in May.")
    (root / "projects" / "beta" / "plan.md").write_text("Alpha cutover is in June.")
    monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value=None))
    return root


async def _sync(engine, root):
    return await folder_sync.sync_folder(engine, root=str(root), check_contradictions=False)


def _sources(qdrant):
    return sorted({p["payload"]["source"] for p in qdrant.points.values()})


async def _longest_stall(coro) -> float:
    """Longest gap between event-loop ticks while *coro* runs."""
    worst = 0.0
    done = False

    async def ticker():
        nonlocal worst
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            worst, last = max(worst, now - last), now

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    try:
        await coro
    finally:
        done = True
        await task
    return worst


def _slow(fn, seconds=0.3):
    def wrapper(*args, **kwargs):
        time.sleep(seconds)
        return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# #16 scraper must not reach internal addresses
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status=200, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self.ok = status < 400


@pytest.fixture
def dns(monkeypatch):
    """Resolve test host names without real DNS; IP literals pass through."""
    table = {"blog.example.com": ["93.184.216.34"], "intranet.example.com": ["10.0.0.5"]}
    monkeypatch.setattr(blog_scraper, "_resolve",
                        lambda host: table.get(host, [host]), raising=False)


class TestSSRF:
    @pytest.mark.parametrize("url", [
        "http://127.0.0.1:6333/collections",
        "http://[::1]/admin",
        "http://[::ffff:127.0.0.1]/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://intranet.example.com/wiki",
        "file:///etc/passwd",
    ])
    def test_internal_or_non_http_url_is_never_requested(self, url, dns, monkeypatch):
        get = MagicMock(return_value=_Resp(text="<p>secret</p>"))
        monkeypatch.setattr(blog_scraper.requests.Session, "get", get)
        assert blog_scraper.extract_article(url) is None
        get.assert_not_called()

    def test_redirect_to_internal_address_is_not_followed(self, dns, monkeypatch):
        get = MagicMock(return_value=_Resp(302, headers={"location": "http://127.0.0.1:6333/"}))
        monkeypatch.setattr(blog_scraper.requests.Session, "get", get)
        assert blog_scraper.extract_article("https://blog.example.com/post") is None
        assert get.call_count == 1
        assert get.call_args.kwargs["allow_redirects"] is False

    def test_redirect_to_public_page_is_followed(self, dns, monkeypatch):
        get = MagicMock(side_effect=[
            _Resp(301, headers={"location": "/moved"}),
            _Resp(text="<html><head><title>T</title></head><body>x</body></html>"),
        ])
        monkeypatch.setattr(blog_scraper.requests.Session, "get", get)
        monkeypatch.setattr("trafilatura.extract", lambda *a, **k: "Article body.")
        article = blog_scraper.extract_article("https://blog.example.com/post")
        assert article["text"] == "Article body."
        assert get.call_args.args[0] == "https://blog.example.com/moved"

    def test_discovered_urls_are_limited_to_the_source_host(self, monkeypatch):
        monkeypatch.setattr(blog_scraper, "_discover_sitemap", lambda base: [
            "https://blog.example.com/a",
            "https://www.blog.example.com/b",
            "http://127.0.0.1:6333/collections",
            "https://other.example.net/c",
        ])
        urls = blog_scraper.discover_articles("https://blog.example.com", strategy="sitemap")
        assert urls == ["https://blog.example.com/a", "https://www.blog.example.com/b"]

    def test_manual_scrape_route_honours_scrape_enabled(self, client, monkeypatch):
        scrape = AsyncMock(return_value={"discovered": 0, "ingested": 0})
        monkeypatch.setattr("forge.api.routes.ingest.scrape_blog", scrape)
        monkeypatch.setattr(config, "SCRAPE_ENABLED", False)
        resp = client.post("/api/ingest/blog", json={
            "url": "https://blog.example.com", "name": "B", "creator": "c"})
        assert resp.status_code == 403
        assert "SCRAPE_ENABLED" in resp.json()["detail"]
        scrape.assert_not_called()


# ---------------------------------------------------------------------------
# #17 blog scrape must not freeze the server
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_blog_scrape_does_not_block_the_event_loop(monkeypatch):
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0.3)
    monkeypatch.setattr(blog_scraper, "discover_articles",
                        _slow(lambda *a, **k: ["https://blog.example.com/1"]))
    monkeypatch.setattr(blog_scraper, "extract_article", _slow(lambda url: None))
    stall = await _longest_stall(blog_scraper.scrape_blog(
        {"url": "https://blog.example.com", "creator": "c"}))
    assert stall < 0.2


# ---------------------------------------------------------------------------
# #18 DOCX tracked changes and content controls
# ---------------------------------------------------------------------------

def _xml(body: str):
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    return parse_xml(body.replace("NS", nsdecls("w"), 1))


def _run(text: str, tag: str = "t") -> str:
    return f'<w:r><w:{tag} xml:space="preserve">{text}</w:{tag}></w:r>'


def test_docx_keeps_insertions_content_controls_and_order(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("Schedule", level=1)
    body = document.element.body
    sect = body[-1]
    parts = [
        "<w:p NS>" + _run("Go live is ")
        + '<w:del w:id="1" w:author="a">' + _run("June", "delText") + "</w:del>"
        + '<w:ins w:id="2" w:author="a">' + _run("September") + "</w:ins></w:p>",
        "<w:sdt NS><w:sdtContent><w:p>" + _run("Owner from a content control")
        + "</w:p></w:sdtContent></w:sdt>",
        "<w:tbl NS><w:tr><w:tc><w:p>" + _run("Env") + "</w:p></w:tc><w:tc><w:p>"
        + _run("Region") + "</w:p></w:tc></w:tr>"
        "<w:sdt><w:sdtContent><w:tr><w:tc><w:p>" + _run("prod") + "</w:p></w:tc><w:tc>"
        "<w:tbl><w:tr><w:tc><w:p>" + _run("nested-value") + "</w:p></w:tc></w:tr></w:tbl>"
        "<w:p/></w:tc></w:tr></w:sdtContent></w:sdt></w:tbl>",
        "<w:p NS>" + _run("Closing line") + "</w:p>",
    ]
    for part in parts:
        sect.addprevious(_xml(part))
    path = tmp_path / "tracked.docx"
    document.save(str(path))

    text = load_docx(str(path))["text"]
    assert "June" not in text
    wanted = ["## Schedule", "Go live is September", "Owner from a content control",
              "Env | Region", "prod | nested-value", "Closing line"]
    positions = [text.find(w) for w in wanted]
    assert -1 not in positions, text
    assert positions == sorted(positions), text


# ---------------------------------------------------------------------------
# #19 folder sync must not freeze the server
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_folder_sync_does_not_block_the_event_loop(kb, qdrant, engine, monkeypatch):
    from forge.core import qdrant_client

    (kb / "projects" / "beta" / "plan.md").unlink()
    monkeypatch.setattr(folder_sync, "scan_folder", _slow(folder_sync.scan_folder))
    monkeypatch.setattr(folder_sync, "_sha256", _slow(folder_sync._sha256))
    monkeypatch.setattr(folder_sync, "load_document", _slow(folder_sync.load_document))
    monkeypatch.setattr(qdrant_client, "upsert_points", _slow(qdrant.upsert_points))
    monkeypatch.setattr(qdrant_client, "delete_by_document", _slow(qdrant.delete_by_document))
    assert await _longest_stall(_sync(engine, kb)) < 0.2
    (kb / "projects" / "alpha" / "plan.md").unlink()
    (kb / "keep.md").write_text("Still here.")
    assert await _longest_stall(_sync(engine, kb)) < 0.2


# ---------------------------------------------------------------------------
# #20 titles are scrubbed like bodies
# ---------------------------------------------------------------------------

def _everything_stored(qdrant, engine) -> str:
    return " ".join([
        *(str(p["payload"]) for p in qdrant.points.values()),
        engine.store.nodes_df.to_json(), engine.store.edges_df.to_json(),
    ])


@pytest.mark.usefixtures("redaction_on")
class TestTitlePII:
    @pytest.mark.asyncio
    async def test_folder_document_title(self, kb, qdrant, engine):
        (kb / "projects" / "alpha" / "plan.md").write_text(
            f"# Escalation for {EMAIL}\n\nCall the on-call owner.")
        await _sync(engine, kb)
        assert EMAIL not in _everything_stored(qdrant, engine)

    @pytest.mark.asyncio
    async def test_note_title_and_path(self, kb, qdrant, engine):
        result = await notes.add_note(
            engine, f"{PHONE} call back about the queue\nMore detail.",
            entity="alpha", check_contradictions=False)
        assert PHONE not in _everything_stored(qdrant, engine)
        assert PHONE.replace("-", "") not in result["path"].replace("-", "")
        written = open(os.path.join(config.DATA_DIR, result["path"]), encoding="utf-8").read()
        assert PHONE not in written.split("---")[1]

    @pytest.mark.asyncio
    async def test_blog_title(self, monkeypatch):
        ingest = AsyncMock(return_value=1)
        monkeypatch.setattr(blog_scraper, "ingest_chunks", ingest)
        monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
        monkeypatch.setattr(blog_scraper, "discover_articles",
                            lambda *a, **k: ["https://blog.example.com/t"])
        monkeypatch.setattr(blog_scraper, "extract_article", lambda url: {
            "url": url, "title": f"Mail {EMAIL}", "text": "A body unique to this test."})
        await blog_scraper.scrape_blog({"url": "https://blog.example.com", "creator": "c"})
        assert EMAIL not in ingest.call_args.kwargs["title"]

    @pytest.mark.parametrize("target,request_kwargs", [
        ("forge.api.routes.ingest.ingest_chunks", {
            "url": "/api/ingest/documents", "data": {"title": f"For {EMAIL}"},
            "files": {"file": ("a.txt", b"Body text.", "text/plain")}}),
        ("forge.api.routes.ingest.ingest_chunks", {
            "url": "/api/ingest/auto-capture",
            "json": {"title": f"For {EMAIL}",
                     "messages": [{"role": "user", "content": "Body text."}]}}),
        ("forge.ingest.conversation_miner.ingest_chunks", {
            "url": "/api/ingest/conversations", "data": {"title": f"For {EMAIL}"},
            "files": {"file": ("c.md", b"User: hello\n\nAssistant: hi", "text/markdown")}}),
    ])
    def test_upload_route_titles(self, target, request_kwargs, client, monkeypatch):
        ingest = AsyncMock(return_value=1)
        monkeypatch.setattr(target, ingest)
        resp = client.post(**request_kwargs)
        assert resp.status_code == 200, resp.text
        assert EMAIL not in ingest.call_args.kwargs["title"]
        assert EMAIL not in resp.text


# ---------------------------------------------------------------------------
# #21 edited documents drop their old contradiction edges
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_editing_a_document_expires_its_auto_contradictions(
        kb, qdrant, engine, monkeypatch):
    await _sync(engine, kb)
    monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={"conflict": False}))
    a = engine.store.get_node_by_name("doc: projects/alpha/plan.md")
    b = engine.store.get_node_by_name("doc: projects/beta/plan.md")
    auto = engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.contradicts,
                           source=EdgeSource.auto_discovered, metadata={"topic": "cutover"})
    manual = engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.contradicts,
                             source=EdgeSource.manual, metadata={"topic": "owner"})
    engine.store.save()

    (kb / "projects" / "beta" / "plan.md").write_text("Alpha cutover is in May. Fixed.")
    await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=True, background_checks=False)

    edges = engine.store.edges_df.set_index("id")
    assert edges.loc[auto.id, "valid_to"]
    assert not edges.loc[manual.id, "valid_to"]


# ---------------------------------------------------------------------------
# #22 a missing or unreadable folder is not a mass deletion
# ---------------------------------------------------------------------------

class TestMassDeletion:
    @pytest.mark.asyncio
    async def test_empty_folder_deletes_nothing(self, kb, qdrant, engine):
        await _sync(engine, kb)
        before = _sources(qdrant)
        for path in kb.rglob("*.md"):
            path.unlink()
        summary = await _sync(engine, kb)
        assert summary["deleted"] == 0
        assert _sources(qdrant) == before
        assert any("empty" in e["error"] for e in summary["errors"])

    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                        reason="root ignores directory permissions")
    @pytest.mark.asyncio
    async def test_unreadable_subfolder_is_kept(self, kb, qdrant, engine):
        (kb / "note.md").write_text("A top level note.")
        await _sync(engine, kb)
        (kb / "note.md").unlink()
        locked = kb / "projects" / "beta"
        locked.chmod(0)
        try:
            summary = await _sync(engine, kb)
        finally:
            locked.chmod(0o755)
        assert summary["deleted"] == 1  # the note that really was removed
        assert "projects/beta/plan.md" in _sources(qdrant)
        assert "note.md" not in _sources(qdrant)
        assert any("projects/beta" in e["path"] for e in summary["errors"])

    @pytest.mark.asyncio
    async def test_unstatable_file_is_kept(self, kb, qdrant, engine):
        await _sync(engine, kb)
        target = kb / "projects" / "beta" / "plan.md"
        target.unlink()
        target.symlink_to(kb / "does-not-exist.md")
        summary = await _sync(engine, kb)
        assert summary["deleted"] == 0
        assert "projects/beta/plan.md" in _sources(qdrant)
        assert summary["errors"]


# ---------------------------------------------------------------------------
# #23 a failed delete is retried, not forgotten
# ---------------------------------------------------------------------------

class TestFailedDelete:
    @pytest.mark.asyncio
    async def test_removed_file_stays_pending_until_delete_works(
            self, kb, qdrant, engine, monkeypatch):
        from forge.core import qdrant_client

        await _sync(engine, kb)
        (kb / "projects" / "beta" / "plan.md").unlink()
        monkeypatch.setattr(qdrant_client, "delete_by_document", lambda doc_id: False)
        summary = await _sync(engine, kb)
        assert summary["deleted"] == 0
        assert summary["errors"][0]["path"] == "projects/beta/plan.md"

        monkeypatch.setattr(qdrant_client, "delete_by_document", qdrant.delete_by_document)
        summary = await _sync(engine, kb)
        assert summary["deleted"] == 1
        assert _sources(qdrant) == ["projects/alpha/plan.md"]

    @pytest.mark.asyncio
    async def test_edited_file_adds_nothing_until_old_chunks_are_gone(
            self, kb, qdrant, engine, monkeypatch):
        from forge.core import qdrant_client

        await _sync(engine, kb)
        count = len(qdrant.points)
        (kb / "projects" / "beta" / "plan.md").write_text("Rewritten: cutover is in July.")
        monkeypatch.setattr(qdrant_client, "delete_by_document", lambda doc_id: False)
        summary = await _sync(engine, kb)
        assert summary["updated"] == 0
        assert summary["errors"]
        assert len(qdrant.points) == count

        monkeypatch.setattr(qdrant_client, "delete_by_document", qdrant.delete_by_document)
        summary = await _sync(engine, kb)
        assert summary["updated"] == 1
        assert len(qdrant.points) == count
        assert any("July" in p["payload"]["text"] for p in qdrant.points.values())
