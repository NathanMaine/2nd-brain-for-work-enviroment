"""Regression tests for defects the independent review found in the audit fixes."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import forge.config as config
from forge.api import main
from forge.core import embeddings, llm_client, qdrant_client, retrieval
from forge.graph import analysis
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource, NodeType
from forge.graph.store import GraphStore
from forge.ingest import blog_scraper, folder_sync, notes
from forge.ingest.document_loader import load_docx
from forge.layers.compressor import compress
from forge.mcp import tools
from tests.fakes import FakeQdrant


@pytest.fixture
def client(monkeypatch):
    """The app without startup work; other tests leave their mocks on the module."""
    monkeypatch.setattr(main, "guardrails_engine", None)
    monkeypatch.setattr(main, "graph_engine", None)
    return TestClient(main.app)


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
    return root


def _model(monkeypatch, verdict):
    mock = AsyncMock(return_value=verdict)
    monkeypatch.setattr(llm_client, "classify_json", mock)
    return mock


_NO_CONFLICT = {"conflict": False}
_CONFLICT = {"conflict": True, "confidence": 0.9, "subject": "cutover",
             "claim_1": "May", "claim_2": "June"}


async def _sync(engine, root, check=True):
    return await folder_sync.sync_folder(engine, root=str(root), check_contradictions=check, background_checks=False)


def _active_conflicts(engine):
    df = engine.store.edges_df
    return df[(df["edge_type"] == "contradicts") & df["valid_to"].isna()]["id"].tolist()


async def _synced_with_conflict(engine, kb, monkeypatch):
    model = _model(monkeypatch, _CONFLICT)
    await _sync(engine, kb)
    assert len(_active_conflicts(engine)) == 1
    return model, _active_conflicts(engine)[0]


def _edit(kb):
    (kb / "projects" / "beta" / "plan.md").write_text("Alpha cutover is in June. Confirmed.")


# ---------------------------------------------------------------------------
# 1. An edit must never lose a contradiction because the re-check did not run
# ---------------------------------------------------------------------------

class TestRecheck:
    @pytest.mark.asyncio
    async def test_model_outage_keeps_the_conflict_and_retries(
            self, kb, qdrant, engine, monkeypatch):
        _, old = await _synced_with_conflict(engine, kb, monkeypatch)
        _edit(kb)
        model = _model(monkeypatch, None)
        summary = await _sync(engine, kb)
        assert model.await_count >= 1
        assert summary["errors"]
        assert _active_conflicts(engine) == [old]

        _model(monkeypatch, _NO_CONFLICT)
        summary = await _sync(engine, kb)  # the file itself is unchanged now
        assert summary["errors"] == []
        assert _active_conflicts(engine) == []

    @pytest.mark.asyncio
    async def test_conflict_that_still_holds_is_replaced_once(
            self, kb, qdrant, engine, monkeypatch):
        _, old = await _synced_with_conflict(engine, kb, monkeypatch)
        _edit(kb)
        await _sync(engine, kb)
        active = _active_conflicts(engine)
        assert len(active) == 1 and active != [old]

    @pytest.mark.asyncio
    async def test_checks_disabled_keeps_the_conflict_until_one_runs(
            self, kb, qdrant, engine, monkeypatch):
        _, old = await _synced_with_conflict(engine, kb, monkeypatch)
        _edit(kb)
        await _sync(engine, kb, check=False)
        assert _active_conflicts(engine) == [old]
        _model(monkeypatch, _NO_CONFLICT)
        await _sync(engine, kb)
        assert _active_conflicts(engine) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("broken", ["get_document_chunks", "search_vectors"])
    async def test_vector_database_outage_keeps_the_conflict(
            self, broken, kb, qdrant, engine, monkeypatch):
        _, old = await _synced_with_conflict(engine, kb, monkeypatch)
        _edit(kb)

        def down(*args, **kwargs):
            raise qdrant_client.VectorStoreUnavailable("down")

        monkeypatch.setattr(qdrant_client, broken, down)
        summary = await _sync(engine, kb)
        assert summary["errors"]
        assert _active_conflicts(engine) == [old]

    def test_chunk_scroll_failure_is_not_an_empty_document(self, monkeypatch):
        def down(*args, **kwargs):
            raise RuntimeError("connection refused")

        monkeypatch.setattr(qdrant_client, "_post", down)
        with pytest.raises(qdrant_client.VectorStoreUnavailable):
            qdrant_client.get_document_chunks("doc-id")


# ---------------------------------------------------------------------------
# 2. DOCX special characters
# ---------------------------------------------------------------------------

def test_docx_keeps_non_breaking_hyphens(tmp_path):
    import docx
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    document = docx.Document()
    para = parse_xml(
        f"<w:p {nsdecls('w')}><w:r><w:t>SSN 123</w:t><w:noBreakHyphen/><w:t>45</w:t>"
        "<w:noBreakHyphen/><w:t>6789</w:t><w:ptab/><w:t>end</w:t></w:r></w:p>")
    document.element.body[-1].addprevious(para)
    path = tmp_path / "h.docx"
    document.save(str(path))
    assert load_docx(str(path))["text"] == "SSN 123-45-6789\tend"


# ---------------------------------------------------------------------------
# 3. add_note must report what it found and what it could not check
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("failure,found", [
    (analysis.ContradictionCheckIncomplete([{"subject": "cutover"}], 1, 2), 1),
    (retrieval.RetrievalUnavailable("vector database unreachable"), 0),
])
async def test_note_reports_an_incomplete_check(
        failure, found, kb, qdrant, engine, monkeypatch):
    monkeypatch.setattr(analysis, "check_document_contradictions",
                        AsyncMock(side_effect=failure))
    result = await notes.add_note(engine, "Cutover moved.", entity="alpha",
                                  check_contradictions=True)
    assert result["stored"] is True
    assert result["incomplete"] is True
    assert len(result["contradictions"]) == found


# ---------------------------------------------------------------------------
# 4. A vector database outage is not "nothing found"
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mcp_search_reports_an_outage(monkeypatch):
    monkeypatch.setattr(embeddings, "get_embedding", AsyncMock(return_value=[0.1]))

    def down(*args, **kwargs):
        raise qdrant_client.VectorStoreUnavailable("down")

    monkeypatch.setattr(qdrant_client, "search_vectors", down)
    result = json.loads(await tools.search_experts("anything"))
    assert result.get("error")


def test_dashboard_shows_search_errors():
    script = open("web/app.js", encoding="utf-8").read()
    body = script[script.index("async function doSearch"):]
    body = body[:body.index("No results found")]
    assert "data.error" in body


# ---------------------------------------------------------------------------
# 5. DNS rebinding: check the address actually connected to
# ---------------------------------------------------------------------------

def test_scraper_refuses_a_name_that_rebinds_to_loopback(monkeypatch):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<html><body><p>internal secret page</p></body></html>")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # The first lookup (the guard) sees a public address; the connection does not.
    monkeypatch.setattr(blog_scraper, "_resolve", lambda host: ["93.184.216.34"])
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    try:
        assert blog_scraper.extract_article(f"http://127.0.0.1:{server.server_port}/x") is None
    finally:
        server.shutdown()
    assert hits == []


# ---------------------------------------------------------------------------
# 7. Other local web apps and cross-site reads
# ---------------------------------------------------------------------------

_PING = {"jsonrpc": "2.0", "id": 1, "method": "ping"}


class TestBrowserCallers:
    @pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:8090"])
    def test_write_from_another_local_origin_is_refused(self, client, origin):
        resp = client.post("/mcp", json=_PING,
                           headers={"Host": "localhost:8090", "Origin": origin})
        assert resp.status_code == 403

    def test_reverse_proxy_host_listed_by_the_user_is_accepted(self, client, monkeypatch):
        monkeypatch.setattr(config, "EXTRA_HOSTS", {"brain.corp"})
        resp = client.post("/mcp", json=_PING, headers={
            "Host": "localhost:8090", "Origin": "https://brain.corp"})
        assert resp.status_code == 200

    @pytest.mark.parametrize("site", ["cross-site", "same-site"])
    def test_cross_origin_api_read_is_refused(self, client, site):
        resp = client.get("/api/search?q=x", headers={"Sec-Fetch-Site": site})
        assert resp.status_code == 403

    @pytest.mark.parametrize("path,site", [("/", "cross-site"), ("/v1/models", "same-origin"),
                                           ("/v1/models", "none")])
    def test_normal_browsing_still_works(self, client, path, site):
        assert client.get(path, headers={"Sec-Fetch-Site": site}).status_code == 200


# ---------------------------------------------------------------------------
# 8. Content parts that are not objects
# ---------------------------------------------------------------------------

def test_string_content_parts_are_rejected(client, monkeypatch):
    model = AsyncMock()
    monkeypatch.setattr(llm_client, "chat_completion", model)
    resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": ["my ssn 123-45-6789"]}]})
    assert resp.status_code == 400
    model.assert_not_called()


# ---------------------------------------------------------------------------
# 9. Manual edges, empty node names, negated adverbs
# ---------------------------------------------------------------------------

def test_discovery_does_not_overwrite_a_manual_edge(engine):
    engine.add_entity("a", NodeType.expert)
    engine.add_entity("b", NodeType.expert)
    manual = engine.add_relationship("a", "b", "agrees_with", edge_source=EdgeSource.manual,
                                     confidence=1.0, summary="mine")
    again = engine.add_relationship("a", "b", "agrees_with", confidence=0.6, summary="model")
    assert again.id == manual.id
    assert again.confidence == 1.0
    assert again.metadata["summary"] == "mine"


def test_empty_node_name_is_a_bad_request(client, engine, monkeypatch):
    monkeypatch.setattr(main, "graph_engine", engine)
    resp = client.post("/api/graph/nodes", json={"name": "", "node_type": "concept"})
    assert resp.status_code == 400


@pytest.mark.parametrize("text", [
    "The owner is not clearly defined.",
    "This is not actually approved.",
    "It isn't basically done.",
])
def test_compression_keeps_negated_adverbs(text):
    assert compress(text, level=1) == text


# ---------------------------------------------------------------------------
# 6. Guards for fixes that had no failing test when reverted
# ---------------------------------------------------------------------------

def test_chat_asks_for_strict_retrieval(client, monkeypatch):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(llm_client, "chat_completion", AsyncMock(return_value={"choices": []}))
    client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert search.await_args.kwargs["strict"] is True


@pytest.mark.asyncio
async def test_token_check_ignores_the_rebuilt_url(monkeypatch):
    monkeypatch.setattr(config, "FORGE_API_TOKEN", "secret")
    request = SimpleNamespace(scope={"path": "/api/experts"}, url=SimpleNamespace(path="/x"),
                              headers={}, query_params={})
    resp = await main.require_api_token(request, AsyncMock())
    assert resp.status_code == 401


def _incomplete(conflicts, unchecked=1):
    return AsyncMock(side_effect=analysis.ContradictionCheckIncomplete(conflicts, unchecked, 2))


@pytest.mark.parametrize("conflicts,unchecked,status", [([], 2, 503), ([{"subject": "s"}], 1, 200)])
def test_scan_route_reports_an_incomplete_check(
        conflicts, unchecked, status, client, engine, monkeypatch):
    monkeypatch.setattr(main, "graph_engine", engine)
    monkeypatch.setattr(analysis, "scan_contradictions", _incomplete(conflicts, unchecked))
    resp = client.post("/api/contradictions/scan", json={"topic": "t"})
    assert resp.status_code == status
    if status == 200:
        assert resp.json()["incomplete"] is True


@pytest.mark.asyncio
async def test_mcp_scan_reports_an_incomplete_check(engine, monkeypatch):
    monkeypatch.setattr(tools, "_get_engine", lambda: engine)
    monkeypatch.setattr(analysis, "scan_contradictions", _incomplete([{"subject": "s"}]))
    result = json.loads(await tools.scan_contradictions("t"))
    assert result["incomplete"] is True and result["error"] and result["count"] == 1


@pytest.mark.asyncio
async def test_sync_reports_an_incomplete_check(kb, qdrant, engine, monkeypatch):
    monkeypatch.setattr(analysis, "check_document_contradictions", _incomplete([]))
    summary = await _sync(engine, kb)
    assert any("incomplete" in e["error"] for e in summary["errors"])


# ---------------------------------------------------------------------------
# Second pass: capped re-checks, backup rotation, retries
# ---------------------------------------------------------------------------

def _judge_dates(monkeypatch):
    """A model that sees a conflict only when both dates are in front of it."""
    async def classify(prompt, **kwargs):
        return _CONFLICT if "May" in prompt and "June" in prompt else _NO_CONFLICT

    mock = AsyncMock(side_effect=classify)
    monkeypatch.setattr(llm_client, "classify_json", mock)
    return mock


_FILLER = "\n\n".join(
    f"Section {n}: unrelated staffing notes about office plants and parking." for n in range(30))


_PASSAGE = "Alpha cutover is in {month}. The Alpha cutover date is {month}, alpha cutover: {month}."


class TestCappedRecheck:
    async def _setup(self, kb, engine, monkeypatch):
        monkeypatch.setattr(config, "CHUNK_SIZE", 90)
        monkeypatch.setattr(config, "CHUNK_OVERLAP", 0)
        long_doc = kb / "projects" / "alpha" / "plan.md"
        long_doc.write_text(_FILLER + "\n\n" + _PASSAGE.format(month="May"))
        (kb / "projects" / "beta" / "plan.md").write_text(_PASSAGE.format(month="June"))
        _judge_dates(monkeypatch)
        await _sync(engine, kb)
        assert len(_active_conflicts(engine)) == 1
        return long_doc

    @pytest.mark.asyncio
    async def test_unrelated_edit_keeps_a_conflict_past_the_cap(
            self, kb, qdrant, engine, monkeypatch):
        long_doc = await self._setup(kb, engine, monkeypatch)
        long_doc.write_text(long_doc.read_text() + "\n\nOwner: ops.")
        summary = await _sync(engine, kb)
        assert summary["errors"] == []
        assert len(_active_conflicts(engine)) == 1

    @pytest.mark.asyncio
    async def test_correcting_the_passage_past_the_cap_clears_it(
            self, kb, qdrant, engine, monkeypatch):
        long_doc = await self._setup(kb, engine, monkeypatch)
        long_doc.write_text(_FILLER + "\n\n" + _PASSAGE.format(month="June"))
        await _sync(engine, kb)
        assert _active_conflicts(engine) == []


@pytest.mark.asyncio
async def test_new_document_is_checked_once_the_model_recovers(kb, qdrant, engine, monkeypatch):
    _model(monkeypatch, None)
    summary = await _sync(engine, kb)
    assert summary["errors"] and _active_conflicts(engine) == []
    _model(monkeypatch, _CONFLICT)
    summary = await _sync(engine, kb)  # no file changed
    assert summary["errors"] == []
    assert len(_active_conflicts(engine)) == 1


@pytest.mark.asyncio
async def test_a_dead_model_is_not_called_for_every_pending_document(
        kb, qdrant, engine, monkeypatch):
    for n in range(10):
        (kb / "projects" / "alpha" / f"note{n}.md").write_text(f"Alpha cutover detail {n}.")
    model = _model(monkeypatch, None)
    summary = await _sync(engine, kb)
    assert model.await_count <= 9
    assert any("later sync" in e["error"] for e in summary["errors"])


def test_saving_an_unchanged_graph_keeps_the_previous_backup(engine):
    engine.add_entity("first", NodeType.expert)
    engine.store.save()
    engine.add_entity("second", NodeType.expert)
    engine.store.save()
    engine.store.save()
    engine.store.save()
    backup = engine.store.data_dir + "/nodes.parquet.bak"
    import pandas as pd
    assert list(pd.read_parquet(backup)["name"]) == ["first"]


@pytest.mark.asyncio
async def test_failing_documents_do_not_starve_the_others(kb, qdrant, engine, monkeypatch):
    for n in range(3):
        (kb / "projects" / "alpha" / f"a{n}.md").write_text(f"Alpha broken page {n}.")
    checked: list[str] = []

    async def check(engine, document_id, **kwargs):
        path = next(p["payload"]["source"] for p in qdrant.points.values()
                    if p["payload"]["document_id"] == document_id)
        if "/a" in path:
            raise analysis.ContradictionCheckIncomplete([], 2, 2)
        checked.append(path)
        return []

    monkeypatch.setattr(analysis, "check_document_contradictions", check)
    for _ in range(3):
        await _sync(engine, kb)
    assert "projects/beta/plan.md" in checked
