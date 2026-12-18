"""Redaction is off unless PII_REDACTION is set: what goes in is what is stored and sent.

The deployment runs on a secure network and needs the real chat content and
the real data. Tests of the redaction itself switch it on.
"""
import json
import threading
import zipfile
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import forge.config as config
from forge.api import main
from forge.api.routes import ingest as ingest_routes
from forge.core import llm_client, retrieval
from forge.graph import analysis
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource, EdgeType, NodeType
from forge.graph.store import GraphStore
from forge.guardrails.rails import GuardrailsEngine
from forge.ingest import blog_scraper, conversation_miner, document_loader, folder_sync, notes
from forge.ingest.conversation_miner import normalize_conversation
from forge.ingest.document_loader import load_document
from forge.layers.engine import get_context
from tests.fakes import FakeQdrant

SECRETS = "SSN 123-45-6789, mail jane.doe@example.com, host 192.168.1.5, id 1766000000"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "guardrails_engine", GuardrailsEngine())
    monkeypatch.setattr(main, "graph_engine", None)
    return TestClient(main.app)


@pytest.fixture
def qdrant(monkeypatch):
    return FakeQdrant().install(monkeypatch)


@pytest.fixture
def engine(tmp_path):
    return GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))


def _stored(qdrant) -> str:
    return " ".join(p["payload"]["text"] + " " + p["payload"]["title"]
                    for p in qdrant.points.values())


def test_redaction_is_off_by_default():
    assert config.PII_REDACTION is False


@pytest.mark.asyncio
async def test_folder_files_are_indexed_verbatim(qdrant, engine, tmp_path, monkeypatch):
    root = tmp_path / "Knowledge"
    root.mkdir()
    (root / "runbook.md").write_text(f"# Escalate to jane.doe@example.com\n\n{SECRETS}")
    monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "manifest.json"))
    await folder_sync.sync_folder(engine, root=str(root), check_contradictions=False)
    assert SECRETS in _stored(qdrant)
    assert "[REDACTED]" not in _stored(qdrant)


@pytest.mark.asyncio
async def test_notes_are_indexed_verbatim(qdrant, engine, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    result = await notes.add_note(engine, SECRETS, entity="alpha", check_contradictions=False)
    assert SECRETS in _stored(qdrant)
    assert "[REDACTED]" not in _stored(qdrant)
    assert result["pii_scrubbed"] == {}


@pytest.mark.parametrize("target,request_kwargs", [
    ("forge.api.routes.ingest.ingest_chunks", {
        "url": "/api/ingest/documents", "data": {"title": SECRETS},
        "files": {"file": ("a.txt", SECRETS.encode(), "text/plain")}}),
    ("forge.api.routes.ingest.ingest_chunks", {
        "url": "/api/ingest/auto-capture",
        "json": {"title": SECRETS, "messages": [{"role": "user", "content": SECRETS}]}}),
    ("forge.ingest.conversation_miner.ingest_chunks", {
        "url": "/api/ingest/conversations", "data": {"title": SECRETS},
        "files": {"file": ("c.md", f"Human: {SECRETS}\n\nAssistant: ok".encode(),
                           "text/markdown")}}),
])
def test_uploads_are_indexed_verbatim(target, request_kwargs, client, monkeypatch):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(target, ingest)
    resp = client.post(**request_kwargs)
    assert resp.status_code == 200, resp.text
    assert SECRETS in " ".join(ingest.call_args.kwargs["chunks"])
    assert ingest.call_args.kwargs["title"] == SECRETS


@pytest.mark.asyncio
async def test_blog_articles_are_indexed_verbatim(monkeypatch):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(blog_scraper, "ingest_chunks", ingest)
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
    monkeypatch.setattr(blog_scraper, "discover_articles",
                        lambda *a, **k: ["https://blog.example.com/v"])
    monkeypatch.setattr(blog_scraper, "extract_article", lambda url: {
        "url": url, "title": SECRETS, "text": f"Verbatim blog body. {SECRETS}"})
    await blog_scraper.scrape_blog({"url": "https://blog.example.com", "creator": "c"})
    assert SECRETS in " ".join(ingest.call_args.kwargs["chunks"])
    assert ingest.call_args.kwargs["title"] == SECRETS


def test_chat_content_reaches_search_and_the_model_unchanged(client, monkeypatch):
    search = AsyncMock(return_value=[])
    model = AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(llm_client, "chat_completion", model)
    messages = [{"role": "system", "content": SECRETS},
                {"role": "user", "content": [{"type": "text", "text": SECRETS}]},
                {"role": "tool", "content": SECRETS, "tool_call_id": "t1"},
                {"role": "user", "content": SECRETS}]
    resp = client.post("/v1/chat/completions", json={"messages": messages})
    assert resp.status_code == 200, resp.text
    assert search.await_args.args[0] == SECRETS
    sent = model.await_args.args[0]  # the proxy adds its own context message
    assert [m for m in sent if m in messages] == messages


# ---------------------------------------------------------------------------
# Real content is needed: nothing is dropped or rewritten on the way
# ---------------------------------------------------------------------------

def _kept(text: str) -> str:
    return "\n".join(m["content"] for m in normalize_conversation(text))


@pytest.mark.parametrize("transcript", [
    "User: alpha question\n\nAssistant: beta answer",
    "Meeting preamble line\nHuman: alpha question\nAssistant: beta answer",
    "Intro line\nSystem: payments-api\nalpha question\nbeta answer",
    "alpha question first\n\nAssistant: beta answer\n\nUser: gamma follow up",
])
def test_transcripts_keep_every_turn(transcript):
    text = _kept(transcript)
    for line in transcript.splitlines():
        content = line.split(":", 1)[-1].strip()
        assert content in text


def test_user_turns_keep_their_role():
    messages = normalize_conversation("User: alpha question\n\nAssistant: beta answer")
    assert [m["role"] for m in messages] == ["user", "assistant"]


@pytest.mark.parametrize("transcript", [
    "jane [10:30 AM] alpha question\nsecond line of it\njohn.doe [10:31 AM] beta answer",
    "Release notes\nplease ask <@U12345> to review the alpha plan\nrollback is gamma",
])
def test_slack_text_keeps_every_line(transcript):
    text = _kept(transcript)
    for word in ("alpha", "second line of it", "beta answer", "Release notes",
                 "please ask", "rollback is gamma"):
        if word in transcript:
            assert word in text


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript, expected", [
    ("Human: ship it?\nAssistant: yes\nSystem: Ubuntu 22.04",
     ("Human: ship it?", "Assistant: yes", "System: Ubuntu 22.04")),
    ("alice [10:30 AM] alpha\nbob [10:31 AM] beta answer",
     ("alice [10:30 AM] alpha", "bob [10:31 AM] beta answer")),
    ('{"role": "user", "content": "alpha"}\n{"role": "assistant", "content": "beta"}',
     ("user: alpha", "assistant: beta")),
])
async def test_indexed_conversation_says_who_said_what(monkeypatch, transcript, expected):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(conversation_miner, "ingest_chunks", ingest)
    await conversation_miner.mine_conversation(transcript, creator="alice")
    stored = str(ingest.call_args)
    for piece in expected:
        assert piece in stored


_RAW = 'The owner actually wrote "actually".\n\nservices:\n    api:\n        replicas: 2'


@pytest.mark.asyncio
async def test_context_is_not_compressed_by_default(monkeypatch):
    async def search_fn(query, limit=10, expert=None):
        return [{"text": _RAW, "expert": "alpha", "title": "t", "source": "s", "score": 1.0}]

    ctx = await get_context(query="q", max_layer=2, search_fn=search_fn)
    assert _RAW in ctx.as_text()


def test_search_route_does_not_compress_by_default(client, monkeypatch):
    hits = [{"text": _RAW, "expert": "alpha", "title": "t", "source": "s", "score": 1.0, "id": str(n)}
            for n in range(12)]
    monkeypatch.setattr(retrieval, "hybrid_search", AsyncMock(return_value=hits))
    body = client.get("/api/search?q=owner&layers=2").json()
    assert _RAW in body["context"]["layer_2"]


def test_chat_redaction_does_not_depend_on_guardrails(client, monkeypatch, redaction_on):
    monkeypatch.setattr(main, "guardrails_engine", None)
    search = AsyncMock(return_value=[])
    model = AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(llm_client, "chat_completion", model)
    client.post("/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "mail jane.doe@example.com"}]})
    assert "jane.doe" not in str(model.await_args.args[0])
    assert "jane.doe" not in search.await_args.args[0]


def test_retired_setting_is_reported(monkeypatch, caplog):
    monkeypatch.setenv("KNOWLEDGE_SCRUB_PII", "true")
    config.warn_retired_settings()
    assert "PII_REDACTION" in caplog.text


@pytest.mark.asyncio
async def test_recheck_comparison_runs_off_the_event_loop(monkeypatch):
    threads = []
    monkeypatch.setattr(analysis.qdrant_client, "get_document_chunks", lambda *a, **k: [])
    monkeypatch.setattr(analysis, "_stale_targets", lambda *a: [])
    monkeypatch.setattr(analysis, "_stale_pairs",
                        lambda *a: threads.append(threading.current_thread()) or [])
    await analysis.check_document_contradictions(None, "d", stale=frozenset({"e"}))
    assert threads and threads[0] is not threading.main_thread()


@pytest.mark.asyncio
@pytest.mark.parametrize("export, expected", [
    ('{"messages": [{"role": "user", "content": "ship gamma"}]}', ("ship gamma",)),
    ('{"role": "assistant", "content": "", "tool_calls": [{"name": "kubectl"}]}\n'
     'plain delta line', ("kubectl", "plain delta line")),
    ('{"role": "user", "content": "alpha"}\n{"type": "summary", "summary": "epsilon"}',
     ("user: alpha", "epsilon")),
])
async def test_json_exports_lose_nothing(monkeypatch, export, expected):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(conversation_miner, "ingest_chunks", ingest)
    await conversation_miner.mine_conversation(export, creator="alice")
    stored = str(ingest.call_args)
    for piece in expected:
        assert piece in stored


def test_auto_capture_keeps_message_parts(client, monkeypatch):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(ingest_routes, "ingest_chunks", ingest)
    response = client.post("/api/ingest/auto-capture", json={"messages": [
        {"role": "user", "content": [{"type": "text", "text": "alpha part"}]},
        {"role": "user", "text": "beta text key"},
        {"role": "user"},
    ]})
    stored = str(ingest.call_args)
    assert "user: alpha part" in stored and "user: beta text key" in stored
    assert "'type'" not in stored
    assert response.json()["captured"] == 2


def test_pptx_text_in_grouped_shapes_is_read(tmp_path):
    pptx = pytest.importorskip("pptx")
    deck = pptx.Presentation()
    group = deck.slides.add_slide(deck.slide_layouts[6]).shapes.add_group_shape()
    inner = group.shapes.add_group_shape()
    inner.shapes.add_textbox(0, 0, 100, 100).text_frame.text = "rollback owner is Raj"
    path = tmp_path / "deck.pptx"
    deck.save(path)
    assert "rollback owner is Raj" in load_document(str(path))["text"]


def test_csv_cells_beyond_the_header_are_kept(tmp_path):
    path = tmp_path / "steps.csv"
    path.write_text("step,action\n1,rollback, then page Raj\n", encoding="utf-8")
    assert "then page Raj" in load_document(str(path))["text"]


@pytest.mark.parametrize("name, data", [
    ("cp1252.txt", "Café budget €5".encode("cp1252")),
    ("utf16.txt", "Café budget €5".encode("utf-16")),
    ("cp1252.csv", "item,cost\nCafé budget,€5\n".encode("cp1252")),
    ("stray.md", "Café budget €5 ".encode("utf-8") + b"\xff"),
])
def test_text_files_in_other_encodings_are_readable(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    text = load_document(str(path))["text"]
    assert "Café budget" in text and "€5" in text


def test_fallback_word_reader_indexes_text_not_markup(tmp_path, monkeypatch):
    path = tmp_path / "plan.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml",
                    '<w:document><w:tbl><w:tr><w:tc><w:p><w:r><w:t xml:space="preserve">'
                    'owner Raj</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:document>')
    monkeypatch.setattr(document_loader, "_load_docx_structured", lambda _: None)
    assert load_document(str(path))["text"] == "owner Raj"


_NOTE = "Customer details:\n123-45-6789 is the number\nshe said \"go\""


async def _stored_chunks(monkeypatch, export: str) -> str:
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(conversation_miner, "ingest_chunks", ingest)
    await conversation_miner.mine_conversation(export, creator="alice")
    return "\n".join(ingest.call_args.kwargs["chunks"])


@pytest.mark.asyncio
@pytest.mark.parametrize("record", [
    {"role": "user", "content": _NOTE, "timestamp": "2026-12-16T10:00:00"},
    {"role": "user", "content": [{"type": "text", "text": _NOTE}]},
    {"type": "user", "message": {"role": "user", "content": _NOTE}},
])
async def test_json_records_are_stored_as_readable_text(monkeypatch, record):
    stored = await _stored_chunks(monkeypatch, json.dumps(record))
    assert "Customer details:\n123-45-6789 is the number" in stored
    assert 'she said "go"' in stored


@pytest.mark.asyncio
@pytest.mark.usefixtures("redaction_on")
async def test_json_records_are_redacted_when_asked(monkeypatch):
    record = {"role": "user", "content": _NOTE, "timestamp": "2026-12-16T10:00:00"}
    assert "123-45-6789" not in await _stored_chunks(monkeypatch, json.dumps(record))


@pytest.mark.usefixtures("redaction_on")
def test_auto_captured_tool_calls_are_redacted_when_asked(client, monkeypatch):
    ingest = AsyncMock(return_value=1)
    monkeypatch.setattr(ingest_routes, "ingest_chunks", ingest)
    client.post("/api/ingest/auto-capture", json={"messages": [
        {"role": "assistant", "content": None,
         "tool_calls": [{"function": {"name": "save", "arguments": _NOTE}}]},
    ]})
    stored = "\n".join(ingest.call_args.kwargs["chunks"])
    assert "name: save" in stored and "123-45-6789" not in stored


@pytest.mark.asyncio
async def test_recheck_reads_the_graph_on_the_event_loop(tmp_path, monkeypatch):
    engine = GraphEngine(GraphStore(str(tmp_path)))
    a, b = (engine.add_node(name=f"doc: {d}", node_type=NodeType.document,
                            metadata={"document_id": d}) for d in ("A", "B"))
    edge = engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.contradicts,
                           source=EdgeSource.auto_discovered)
    threads = []
    for name in ("get_edge", "get_node"):
        real = getattr(engine.store, name)
        monkeypatch.setattr(engine.store, name, lambda i, real=real: (
            threads.append(threading.current_thread()), real(i))[1])
    monkeypatch.setattr(analysis.qdrant_client, "get_document_chunks", lambda *a, **k: [])
    await analysis.check_document_contradictions(engine, "A", stale=frozenset({edge.id}))
    assert threads and set(threads) == {threading.main_thread()}


@pytest.mark.asyncio
async def test_partly_stored_note_says_what_is_missing(qdrant, engine, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))

    async def one_short(chunks, **_):
        return len(chunks) - 1

    monkeypatch.setattr(notes, "ingest_chunks", one_short)
    result = await notes.add_note(engine, "delta word " * 200, entity="alpha",
                                  check_contradictions=False)
    assert result["stored"] is True and result["missing_chunks"] == 1
