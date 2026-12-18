"""Regression tests for the graph and MCP findings of the 2026-12-16 audit."""
import json
import os
from unittest.mock import AsyncMock

import pyarrow.parquet as pq
import pytest

from forge.core import llm_client, retrieval
from forge.graph import analysis
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeType, NodeType
from forge.graph.store import GraphStore, GraphStoreCorrupt
from forge.mcp.server import handle_request


@pytest.fixture
def engine(tmp_path):
    return GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))


def _pair(engine):
    a = engine.add_node(name="alice", node_type=NodeType.expert)
    b = engine.add_node(name="widget", node_type=NodeType.project)
    return a, b


def _reload(engine) -> GraphStore:
    return GraphStore(data_dir=engine.store.data_dir)


async def _call(engine, monkeypatch, tool, args) -> dict:
    monkeypatch.setattr("forge.mcp.tools._get_engine", lambda: engine)
    return await handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": tool, "arguments": args}})


class TestBadValuesNeverReachTheStore:  # audit #3, #24
    def test_string_weight_does_not_poison_later_saves(self, engine):
        a, b = _pair(engine)
        engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.covers)
        engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.covers, weight="0.8")
        engine.store.save()
        assert len(_reload(engine).edges_df) == 2

    def test_invalid_weight_leaves_no_row_behind(self, engine):
        a, b = _pair(engine)
        with pytest.raises(ValueError):
            engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.covers, weight="high")
        assert engine.edge_count() == 0

    def test_string_update_does_not_poison_later_saves(self, engine):
        a, b = _pair(engine)
        e = engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.covers)
        engine.store.update_edge(e.id, confidence="0.5")
        engine.store.save()
        assert _reload(engine).get_edge(e.id).confidence == 0.5

    @pytest.mark.parametrize("name", [None, 7, "", "   "])
    def test_bad_node_name_is_rejected_without_a_row(self, engine, name):
        with pytest.raises(ValueError):
            engine.add_node(name=name, node_type=NodeType.expert)
        assert engine.node_count() == 0

    def test_null_name_already_on_disk_is_repaired_on_load(self, engine):
        a, _ = _pair(engine)
        engine.store.nodes_df.loc[engine.store.nodes_df["id"] == a.id, "name"] = None
        engine.store.save()
        assert _reload(engine).get_node(a.id).name == f"unnamed-{a.id[:8]}"

    @pytest.mark.asyncio
    async def test_mcp_coerces_numeric_strings(self, engine, monkeypatch):
        a, b = _pair(engine)
        resp = await _call(engine, monkeypatch, "add_edge", {
            "source_id": a.id, "target_id": b.id, "edge_type": "covers", "weight": "0.8"})
        assert resp["result"]["isError"] is False
        assert json.loads(resp["result"]["content"][0]["text"])["edge"]["weight"] == 0.8

    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", [
        {"weight": "high"}, {"weight": "nan"}, {"weight": 7}, {"confidence": True},
        {"source_id": 5}, {"surprise": 1},
    ])
    async def test_mcp_rejects_wrong_arguments(self, engine, monkeypatch, args):
        a, b = _pair(engine)
        full = {"source_id": a.id, "target_id": b.id, "edge_type": "covers", **args}
        resp = await _call(engine, monkeypatch, "add_edge", full)
        assert resp["error"]["code"] == -32602
        assert engine.edge_count() == 0


class TestCrashSafeSave:  # audit #15
    def test_failed_write_keeps_the_previous_graph(self, engine, monkeypatch):
        _pair(engine)
        engine.store.save()

        def full_disk(self, *args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(pq.ParquetWriter, "write_table", full_disk)
        engine.add_node(name="later", node_type=NodeType.expert)
        with pytest.raises(OSError):
            engine.store.save()
        monkeypatch.undo()
        assert len(_reload(engine).nodes_df) == 2
        assert not [f for f in os.listdir(engine.store.data_dir) if f.endswith(".tmp")]

    def test_previous_generation_is_kept_as_backup(self, engine):
        _pair(engine)
        engine.store.save()
        engine.add_node(name="later", node_type=NodeType.expert)
        engine.store.save()
        assert os.path.exists(os.path.join(engine.store.data_dir, "nodes.parquet.bak"))

    @pytest.mark.parametrize("victim", ["nodes.parquet", "edges.parquet"])
    def test_one_missing_file_is_an_error_not_an_empty_graph(self, engine, victim):
        _pair(engine)
        engine.store.save()
        os.remove(os.path.join(engine.store.data_dir, victim))
        with pytest.raises(GraphStoreCorrupt, match=victim):
            _reload(engine)

    def test_truncated_file_gives_a_plain_message(self, engine):
        _pair(engine)
        engine.store.save()
        with open(os.path.join(engine.store.data_dir, "edges.parquet"), "wb") as fh:
            fh.write(b"PAR1 truncated")
        with pytest.raises(GraphStoreCorrupt, match="edges.parquet"):
            _reload(engine)


class TestRelationshipUpsert:  # audit #13
    def _two(self, engine):
        engine.add_node(name="a", node_type=NodeType.expert)
        engine.add_node(name="b", node_type=NodeType.expert)

    def test_repeat_updates_instead_of_duplicating(self, engine):
        self._two(engine)
        first = engine.add_relationship("a", "b", "agrees_with", topic="Widget", confidence=0.7,
                                        evidence=["1"])
        second = engine.add_relationship("b", "a", "agrees_with", topic="widget ", confidence=0.9,
                                         evidence=["2"])
        assert second.id == first.id and engine.edge_count() == 1
        assert second.confidence == 0.9 and second.evidence == ["1", "2"]

    def test_direction_matters_for_one_way_relationships(self, engine):
        self._two(engine)
        engine.add_relationship("a", "b", "depends_on", topic="t")
        engine.add_relationship("b", "a", "depends_on", topic="t")
        assert engine.edge_count() == 2

    def test_other_topic_is_a_new_edge(self, engine):
        self._two(engine)
        engine.add_relationship("a", "b", "agrees_with", topic="one")
        engine.add_relationship("a", "b", "agrees_with", topic="two")
        assert engine.edge_count() == 2

    def test_expired_relationship_is_not_recreated(self, engine):
        self._two(engine)
        edge = engine.add_relationship("a", "b", "agrees_with", topic="t")
        engine.store.expire_edge(edge.id)
        assert engine.add_relationship("a", "b", "agrees_with", topic="t") is None
        assert engine.edge_count() == 1


class TestAuthorityRanking:  # audit #14
    def test_ranking_does_not_scan_the_tables_per_edge(self, engine, monkeypatch):
        topic = engine.add_node(name="widget design", node_type=NodeType.concept)
        people = [engine.add_node(name=f"p{i}", node_type=NodeType.expert) for i in range(5)]
        for i, person in enumerate(people):
            for _ in range(i):
                engine.add_edge(source_id=person.id, target_id=topic.id, edge_type=EdgeType.expert_in)

        def forbidden(*args, **kwargs):
            raise AssertionError("per-node table scan")

        monkeypatch.setattr(engine.store, "get_node", forbidden)
        monkeypatch.setattr(engine.store, "get_edges_for_node", forbidden)
        ranks = engine.expert_authority("widget")
        assert {r.expert_name: r.edge_count for r in ranks} == {"p1": 1, "p2": 2, "p3": 3, "p4": 4}


def _chunks(n):
    return [{"id": i, "text": f"body-{i}-end", "document_id": f"d{i}", "title": f"t{i}",
             "source": f"s{i}"} for i in range(n)]


class TestContradictionChecks:  # audit #11, #12
    @pytest.mark.asyncio
    async def test_model_outage_is_not_reported_as_no_conflicts(self, engine, monkeypatch):
        monkeypatch.setattr(retrieval, "hybrid_search", AsyncMock(return_value=_chunks(5)))
        llm = AsyncMock(return_value=None)
        monkeypatch.setattr(llm_client, "classify_json", llm)
        with pytest.raises(analysis.ContradictionCheckIncomplete) as err:
            await analysis.scan_contradictions(engine, "t")
        assert err.value.unchecked == err.value.total == 10
        assert llm.await_count == 3  # gives up after three failures in a row

    @pytest.mark.asyncio
    async def test_partial_failure_keeps_the_conflicts_found(self, engine, monkeypatch):
        monkeypatch.setattr(retrieval, "hybrid_search", AsyncMock(return_value=_chunks(3)))
        verdicts = [{"conflict": True, "confidence": 0.9, "subject": "date"}, None, {"conflict": False}]
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(side_effect=verdicts))
        with pytest.raises(analysis.ContradictionCheckIncomplete) as err:
            await analysis.scan_contradictions(engine, "t")
        assert len(err.value.conflicts) == 1 and err.value.unchecked == 1
        assert len(_reload(engine).edges_df) == 1

    @pytest.mark.asyncio
    async def test_pairs_spread_past_the_top_passage(self, engine, monkeypatch):
        monkeypatch.setattr(retrieval, "hybrid_search", AsyncMock(return_value=_chunks(12)))
        seen = []

        async def record(prompt, **kwargs):
            seen.append(prompt)
            return {"conflict": False}

        monkeypatch.setattr(llm_client, "classify_json", record)
        await analysis.scan_contradictions(engine, "t", max_pairs=10)
        assert any("body-2-end" in p and "body-3-end" in p for p in seen)
