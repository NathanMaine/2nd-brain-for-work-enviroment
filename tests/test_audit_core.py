"""Regression tests for the core findings of the 2026-12-16 audit."""
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from forge.core import embeddings, qdrant_client, reranker, retrieval
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore
from forge.ingest import folder_sync
from forge.layers.compressor import compress
from forge.mcp import tools
from tests.fakes import FakeQdrant


def _raising_client(exc):
    class Client:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post(self, *args, **kwargs): raise exc
    return Client


class TestDroppedConnections:  # audit #7
    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", [httpx.ReadError("reset"), httpx.RemoteProtocolError("closed")])
    async def test_embeddings_return_none(self, monkeypatch, exc):
        monkeypatch.setattr(httpx, "AsyncClient", _raising_client(exc))
        assert await embeddings.infer_embedding(["x"]) is None

    @pytest.mark.asyncio
    async def test_reranker_returns_none(self, monkeypatch):
        monkeypatch.setattr("forge.config.RERANK_ENABLED", True)
        monkeypatch.setattr(httpx, "AsyncClient", _raising_client(httpx.ReadError("reset")))
        assert await reranker.rerank_scores("q", ["d"]) is None


def _qdrant_down(*args, **kwargs):
    raise httpx.ConnectError("refused")


class TestQdrantOutage:  # audit #8
    @pytest.mark.asyncio
    async def test_strict_search_raises_instead_of_returning_nothing(self, monkeypatch):
        monkeypatch.setattr(qdrant_client, "_post", _qdrant_down)
        with pytest.raises(retrieval.RetrievalUnavailable):
            await retrieval.hybrid_search("q", vector=[0.1], strict=True)
        assert await retrieval.hybrid_search("q", vector=[0.1]) == []

    @pytest.mark.asyncio
    async def test_mcp_get_context_reports_the_outage(self, monkeypatch):
        monkeypatch.setattr(qdrant_client, "_post", _qdrant_down)
        monkeypatch.setattr(embeddings, "get_embedding", AsyncMock(return_value=[0.1]))
        monkeypatch.setattr(tools, "_get_engine", lambda: None)
        assert "unavailable" in json.loads(await tools.get_context("q"))["error"]


class TestPartialUpsert:  # audit #9
    @pytest.mark.asyncio
    async def test_partly_stored_file_is_retried_until_complete(self, tmp_path, monkeypatch):
        fake = FakeQdrant()
        fake.install(monkeypatch)
        root = tmp_path / "kb"
        (root / "projects" / "alpha").mkdir(parents=True)
        (root / "projects" / "alpha" / "plan.md").write_text("word " * 2000)
        engine = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
        manifest = str(tmp_path / "m.json")
        real = qdrant_client.upsert_points
        monkeypatch.setattr(qdrant_client, "upsert_points", lambda points: real(points[:2]))

        async def run():
            return await folder_sync.sync_folder(engine, str(root), manifest, check_contradictions=False)

        first = await run()
        assert first["added"] == 0 and first["errors"]
        monkeypatch.setattr(qdrant_client, "upsert_points", real)
        second = await run()
        assert not second["errors"] and second["chunks"] > 2
        assert (await run())["unchanged"] == 1


class TestCompressionKeepsMeaning:  # audit #10
    @pytest.mark.parametrize("text", [
        "We confirmed that isn't approved.",
        "Revert the fact that was wrong on the other hand side.",
        "The job runs at the end of the day.",
    ])
    def test_text_is_left_alone(self, text):
        assert compress(text) == text

    def test_conditions_and_causes_survive(self):
        assert compress("In the event that the backup fails, page the owner.").startswith("if the backup")
        assert "because" in compress("Delayed due to the fact that power failed.")

    def test_phrases_only_match_whole_words(self):
        assert compress("Preapproximately and unclearly.") == "Preapproximately and unclearly."
