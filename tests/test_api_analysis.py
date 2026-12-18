"""Tests for the analysis routes: compare, judge, scan, note, folder sync/status."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def engine():
    return MagicMock()


@pytest.fixture
def client(engine):
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine", return_value=engine), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine"), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"), \
         patch("forge.core.qdrant_client.ensure_collection", return_value="exists"):
        from forge.api.main import app
        import forge.api.main as m
        with TestClient(app) as c:
            m.graph_engine = engine
            yield c


class TestAnalysisRoutes:
    def test_compare(self, client, engine):
        fake = AsyncMock(return_value={"relationship": "agrees"})
        with patch("forge.graph.analysis.compare_entities", fake):
            resp = client.post("/api/compare", json={"a": "alpha", "b": "sample-person", "topic": "widget", "persist": True})
        assert resp.status_code == 200 and resp.json() == {"relationship": "agrees"}
        fake.assert_awaited_once_with("alpha", "sample-person", "widget", engine=engine, persist=True)

    def test_compare_validation(self, client):
        assert client.post("/api/compare", json={"a": "x"}).status_code == 422

    def test_judge(self, client):
        fake = AsyncMock(return_value={"verdict": "supported"})
        with patch("forge.graph.analysis.judge_claim", fake):
            resp = client.post("/api/judge", json={"claim": "cutover in May", "expert": "alpha"})
        assert resp.json()["verdict"] == "supported"
        fake.assert_awaited_once_with("cutover in May", topic=None, expert="alpha", limit=6)

    def test_judge_empty_claim_rejected(self, client):
        assert client.post("/api/judge", json={"claim": ""}).status_code == 422

    def test_scan(self, client, engine):
        fake = AsyncMock(return_value=[{"subject": "date"}])
        with patch("forge.graph.analysis.scan_contradictions", fake):
            resp = client.post("/api/contradictions/scan", json={"topic": "cutover"})
        assert resp.json() == {"topic": "cutover", "conflicts": [{"subject": "date"}], "count": 1}

    def test_note(self, client, engine):
        fake = AsyncMock(return_value={"stored": True})
        with patch("forge.ingest.notes.add_note", fake):
            resp = client.post("/api/ingest/note", json={"text": "hi", "entity": "alpha", "entity_type": "project"})
        assert resp.json() == {"stored": True}

    def test_note_bad_type_is_400(self, client):
        with patch("forge.ingest.notes.add_note", AsyncMock(side_effect=ValueError("'planet' is not a valid NodeType"))):
            resp = client.post("/api/ingest/note", json={"text": "hi", "entity": "alpha", "entity_type": "planet"})
        assert resp.status_code == 400

    def test_folder_sync(self, client, engine):
        fake = AsyncMock(return_value={"added": 2})
        with patch("forge.ingest.folder_sync.sync_folder", fake):
            resp = client.post("/api/ingest/folder/sync?check_contradictions=false")
        assert resp.json() == {"added": 2}
        fake.assert_awaited_once_with(engine, check_contradictions=False)

    def test_folder_status(self, client, tmp_path, monkeypatch):
        import forge.config as config
        monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "m.json"))
        data = client.get("/api/ingest/folder/status").json()
        assert data["files_tracked"] == 0 and data["last_sync"] is None

    def test_engine_missing_is_503(self, client):
        import forge.api.main as m
        m.graph_engine = None
        assert client.post("/api/contradictions/scan", json={"topic": "x"}).status_code == 503
