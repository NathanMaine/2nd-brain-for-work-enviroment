"""Timeline: changes are dated by the documents' modified dates, not by when edges were recorded."""
import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import forge.config as config
from forge.api.routes import graph as graph_routes
from forge.core import llm_client
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource, EdgeType, NodeType
from forge.graph.store import GraphStore
from forge.ingest import folder_sync
from tests.fakes import FakeQdrant
from unittest.mock import AsyncMock


@pytest.fixture
def engine(tmp_path):
    return GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))


def _doc(engine, name, modified_at):
    meta = {"modified_at": modified_at} if modified_at else {}
    return engine.add_entity(f"doc: {name}", NodeType.document, **meta)


def _edge(engine, a, b, edge_type=EdgeType.covers):
    return engine.add_edge(source_id=a.id, target_id=b.id, edge_type=edge_type, source=EdgeSource.mined)


def _names(engine, edges):
    return sorted(engine.store.get_node(e.target_id).name for e in edges)


class TestDocumentBasis:
    def test_an_old_document_indexed_today_is_not_a_recent_change(self, engine):
        owner = engine.add_entity("alpha", NodeType.project)
        old = _doc(engine, "old.md", "2026-11-04T10:00:00+00:00")
        new = _doc(engine, "new.md", "2026-12-09T10:00:00+00:00")
        _edge(engine, owner, old)
        _edge(engine, owner, new)
        assert _names(engine, engine.find_changes_since("2026-12-01")) == ["doc: new.md"]

    def test_the_recorded_basis_still_returns_everything_recorded_since(self, engine):
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "old.md", "2026-11-04T10:00:00+00:00"))
        assert len(engine.find_changes_since("2026-12-01", basis="recorded")) == 1

    def test_a_conflict_between_two_documents_is_dated_by_the_newer_one(self, engine):
        a = _doc(engine, "a.md", "2024-03-01T00:00:00+00:00")
        b = _doc(engine, "b.md", "2026-05-01T00:00:00+00:00")
        edge = _edge(engine, a, b, EdgeType.contradicts)
        assert engine.find_changes_since("2026-01-01") == [edge]
        assert engine.find_changes_since("2026-06-01") == []
        assert engine.edge_event_date(edge) == ("2026-05-01T00:00:00+00:00", "document")

    def test_an_edge_between_entities_is_dated_when_it_was_recorded(self, engine):
        a = engine.add_entity("alice", NodeType.expert)
        b = engine.add_entity("bob", NodeType.expert)
        edge = _edge(engine, a, b, EdgeType.related_to)
        assert engine.find_changes_since("2020-01-01") == [edge]
        assert engine.find_changes_since("2099-01-01") == []
        assert engine.edge_event_date(edge) == (edge.created_at, "recorded")

    def test_a_document_without_a_usable_date_falls_back_to_when_it_was_recorded(self, engine):
        owner = engine.add_entity("alpha", NodeType.project)
        for name, date in (("none.md", None), ("junk.md", "last tuesday")):
            edge = _edge(engine, owner, _doc(engine, name, date))
            assert engine.edge_event_date(edge) == (edge.created_at, "recorded")
        assert len(engine.find_changes_since("2020-01-01")) == 2

    def test_a_date_with_a_time_zone_compares_with_a_plain_date(self, engine):
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "x.md", "2026-12-01T00:30:00+00:00"))
        assert len(engine.find_changes_since("2026-12-01")) == 1
        assert len(engine.find_changes_since("2026-12-01T01:00:00")) == 0

    def test_an_offset_other_than_utc_is_converted_before_comparing(self, engine):
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "x.md", "2026-12-01T00:30:00+05:00"))  # 2026-11-30 19:30 UTC
        assert engine.find_changes_since("2026-12-01") == []
        assert len(engine.find_changes_since("2026-11-30T19:00:00")) == 1

    def test_topic_filter_still_applies(self, engine):
        alpha, beta = engine.add_entity("alpha", NodeType.project), engine.add_entity("beta", NodeType.project)
        _edge(engine, alpha, _doc(engine, "a.md", "2026-12-09T00:00:00+00:00"))
        _edge(engine, beta, _doc(engine, "b.md", "2026-12-09T00:00:00+00:00"))
        assert _names(engine, engine.find_changes_since("2026-12-01", topic="alpha")) == ["doc: a.md"]

    def test_bad_basis_or_date_is_rejected(self, engine):
        with pytest.raises(ValueError, match="basis"):
            engine.find_changes_since("2026-12-01", basis="vibes")
        with pytest.raises(ValueError, match="since"):
            engine.find_changes_since("not a date")


@pytest.fixture
def api(engine, monkeypatch):
    monkeypatch.setattr(graph_routes, "_get_engine", lambda: engine)
    app = FastAPI()
    app.include_router(graph_routes.router)
    return TestClient(app)


class TestTimelineRoute:
    def test_document_basis_is_the_default_and_each_edge_says_how_it_was_dated(self, engine, api):
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "old.md", "2026-11-04T10:00:00+00:00"))
        _edge(engine, owner, _doc(engine, "new.md", "2026-12-09T10:00:00+00:00"))
        body = api.get("/api/graph/timeline?since=2026-12-01").json()
        assert body["basis"] == "document" and body["count"] == 1
        assert body["edges"][0]["event_date"] == "2026-12-09T10:00:00+00:00"
        assert body["edges"][0]["date_source"] == "document"

    def test_recorded_basis_can_be_asked_for(self, engine, api):
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "old.md", "2026-11-04T10:00:00+00:00"))
        body = api.get("/api/graph/timeline?since=2026-12-01&basis=recorded").json()
        assert body["basis"] == "recorded" and body["count"] == 1
        assert body["edges"][0]["date_source"] == "recorded"

    def test_unknown_basis_and_bad_date_are_client_errors(self, api):
        assert api.get("/api/graph/timeline?since=2026-12-01&basis=vibes").status_code == 422
        assert api.get("/api/graph/timeline?since=garbage").status_code == 400


class TestTimelineTool:
    @pytest.mark.asyncio
    async def test_the_mcp_tool_uses_document_dates_and_accepts_a_basis(self, engine, monkeypatch):
        from forge.mcp import tools
        monkeypatch.setattr(tools, "_get_engine", lambda: engine)
        owner = engine.add_entity("alpha", NodeType.project)
        _edge(engine, owner, _doc(engine, "old.md", "2026-11-04T10:00:00+00:00"))
        by_doc = json.loads(await tools.graph_timeline(since="2026-12-01"))
        by_record = json.loads(await tools.graph_timeline(since="2026-12-01", basis="recorded"))
        assert (by_doc["count"], by_doc["basis"]) == (0, "document")
        assert (by_record["count"], by_record["basis"]) == (1, "recorded")
        bad = json.loads(await tools.graph_timeline(since="2026-12-01", basis="vibes"))
        assert "error" in bad


@pytest.fixture
def qdrant(monkeypatch):
    return FakeQdrant().install(monkeypatch)


class TestSyncKeepsDocumentDatesCurrent:
    @pytest.mark.asyncio
    async def test_an_edited_file_gets_its_new_date_and_a_stale_node_is_repaired(
            self, tmp_path, qdrant, engine, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "manifest.json"))
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value=None))
        root = tmp_path / "Knowledge"
        (root / "projects" / "alpha").mkdir(parents=True)
        plan = root / "projects" / "alpha" / "plan.md"
        plan.write_text("The plan, first draft.")
        os.utime(plan, (1_762_250_000, 1_762_250_000))  # 2025-11-04
        await folder_sync.sync_folder(engine, root=str(root), check_contradictions=False)
        node = engine.store.get_node_by_name("doc: projects/alpha/plan.md")
        assert node.metadata["modified_at"].startswith("2025-11-04")

        plan.write_text("The plan, second draft.")
        os.utime(plan, (1_765_300_000, 1_765_300_000))  # 2025-12-09
        await folder_sync.sync_folder(engine, root=str(root), check_contradictions=False)
        assert engine.store.get_node_by_name("doc: projects/alpha/plan.md").metadata[
            "modified_at"].startswith("2025-12-09")

        # a node whose date went stale (indexed before this fix) is repaired on the next sync
        engine.store.set_node_metadata(node.id, modified_at="2000-01-01T00:00:00+00:00")
        await folder_sync.sync_folder(engine, root=str(root), check_contradictions=False)
        assert engine.store.get_node_by_name("doc: projects/alpha/plan.md").metadata[
            "modified_at"].startswith("2025-12-09")
