"""End-to-end tests (fake Qdrant + fake embedder + scripted LLM) for:
hybrid retrieval, knowledge folder sync, notes, compare, judge, and
claim-level contradiction detection.
"""
import json
import os
from unittest.mock import AsyncMock

import pytest

import forge.config as config
from forge.core import llm_client, retrieval
from forge.graph import analysis
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource, EdgeType, NodeType
from forge.graph.store import GraphStore
from forge.ingest import folder_sync, notes
from tests.fakes import FakeQdrant


@pytest.fixture
def qdrant(monkeypatch):
    return FakeQdrant().install(monkeypatch)


@pytest.fixture
def engine(tmp_path):
    return GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))


@pytest.fixture
def kb(tmp_path, monkeypatch):
    """A knowledge folder laid out per the SPEC convention."""
    root = tmp_path / "Knowledge"
    (root / "projects" / "alpha").mkdir(parents=True)
    (root / "people").mkdir()
    (root / "decisions").mkdir()
    (root / "projects" / "alpha" / "plan.md").write_text(
        "Alpha cutover is scheduled for May 2026. The queue limit is 500 messages.")
    (root / "people" / "sample-person.md").write_text(
        "Sample Person owns the widget service and the queue configuration.")
    (root / "decisions" / "2026-04-01-widget.md").write_text(
        "Decision: widget moves to the new event bus in Q3.")
    (root / ".hidden.md").write_text("ignore me")
    (root / "projects" / "alpha" / "~$lock.docx").write_text("office lock file")
    (root / "projects" / "alpha" / "placeholder.md").write_text("")
    (root / "projects" / "alpha" / "image.png").write_bytes(b"\x89PNG")
    monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    return root


def _no_llm(monkeypatch):
    mock = AsyncMock(return_value=None)
    monkeypatch.setattr(llm_client, "classify_json", mock)
    return mock


# ---------------------------------------------------------------------------
# Entity mapping and scanning
# ---------------------------------------------------------------------------

class TestEntityMapping:
    @pytest.mark.parametrize("path,expected", [
        ("projects/alpha/plan.md", ("alpha", NodeType.project)),
        ("projects/alpha/sub/deep.md", ("alpha", NodeType.project)),
        ("people/sample-person.md", ("sample-person", NodeType.expert)),
        ("people/sample-person/1on1.md", ("sample-person", NodeType.expert)),
        ("Teams/platform/charter.docx", ("platform", NodeType.team)),
        ("decisions/2026-04-01-widget.md", ("decisions", NodeType.decision)),
        ("misc/notes.md", ("misc", NodeType.concept)),
        ("readme.md", ("general", NodeType.concept)),
    ])
    def test_entity_for(self, path, expected):
        assert folder_sync.entity_for(path) == expected

    def test_scan_skips_hidden_lock_empty_and_unsupported(self, kb):
        found = folder_sync.scan_folder(str(kb))
        assert sorted(found) == [
            "decisions/2026-04-01-widget.md",
            "people/sample-person.md",
            "projects/alpha/plan.md",
        ]

    def test_scan_skips_node_modules_at_any_depth(self, kb):
        for rel in ("node_modules/pkg/README.md", "app/node_modules/dep/docs/guide.md"):
            f = kb / rel
            f.parent.mkdir(parents=True)
            f.write_text("dependency text")
        (kb / "notes_node_modules.md").write_text("a file whose name only contains the word")
        found = folder_sync.scan_folder(str(kb))
        assert not [p for p in found if "node_modules/" in p]
        assert "notes_node_modules.md" in found


# ---------------------------------------------------------------------------
# Folder sync
# ---------------------------------------------------------------------------

class TestFolderSync:
    @pytest.mark.asyncio
    async def test_initial_sync_indexes_and_builds_graph(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        summary = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert summary["added"] == 3 and summary["errors"] == []
        assert summary["chunks"] == 3
        assert qdrant.get_all_expert_names() == ["alpha", "decisions", "sample-person"]

        alpha = engine.get_entity("alpha")
        assert alpha.node_type == NodeType.project
        assert engine.get_entity("sample-person").node_type == NodeType.expert
        doc = engine.get_entity("doc: projects/alpha/plan.md")
        assert doc.node_type == NodeType.document
        covers = [e for e in engine.store.get_edges_for_node(alpha.id) if e.edge_type == EdgeType.covers]
        assert [e.target_id for e in covers] == [doc.id]

        payload = next(iter(qdrant.points.values()))["payload"]
        assert payload["source_type"] == "knowledge"
        assert payload["document_id"] and payload["modified_at"] and payload["path"]

    @pytest.mark.asyncio
    async def test_second_sync_is_incremental(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        again = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert (again["added"], again["updated"], again["unchanged"]) == (0, 0, 3)

    @pytest.mark.asyncio
    async def test_touch_without_content_change_not_reingested(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        path = kb / "people" / "sample-person.md"
        os.utime(path, (1_900_000_000, 1_900_000_000))
        again = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert again["updated"] == 0 and again["unchanged"] == 3

    @pytest.mark.asyncio
    async def test_changed_file_replaces_chunks(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        (kb / "projects" / "alpha" / "plan.md").write_text("Alpha cutover moved to August 2026.")
        again = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert again["updated"] == 1
        texts = [p["payload"]["text"] for p in qdrant.points.values() if p["payload"]["creator"] == "alpha"]
        assert len(texts) == 1 and "August" in texts[0]

    @pytest.mark.asyncio
    async def test_deleted_file_removed_and_edges_expired(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        (kb / "people" / "sample-person.md").unlink()
        again = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert again["deleted"] == 1
        assert "sample-person" not in qdrant.get_all_expert_names()
        doc = engine.get_entity("doc: people/sample-person.md")
        assert all(e.valid_to is not None for e in engine.store.get_edges_for_node(doc.id))

    @pytest.mark.asyncio
    async def test_bad_file_reported_and_others_continue(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        (kb / "projects" / "alpha" / "broken.pdf").write_bytes(b"not a pdf")
        summary = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert summary["added"] == 3
        assert [e["path"] for e in summary["errors"]] == ["projects/alpha/broken.pdf"]

    @pytest.mark.asyncio
    async def test_missing_root_reported(self, engine, tmp_path):
        summary = await folder_sync.sync_folder(engine, root=str(tmp_path / "nope"))
        assert summary["errors"][0]["error"].startswith("knowledge folder not found")

    @pytest.mark.usefixtures("redaction_on")
    @pytest.mark.asyncio
    async def test_pii_scrubbed_when_redaction_is_on(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        (kb / "people" / "sample-person.md").write_text("Sample Person, sample.person@example.com, owns widget.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        texts = " ".join(p["payload"]["text"] for p in qdrant.points.values())
        assert "sample.person@example.com" not in texts and "[REDACTED]" in texts

    @pytest.mark.asyncio
    async def test_manifest_written(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        manifest = json.load(open(config.KNOWLEDGE_MANIFEST))
        assert set(manifest["files"]) == set(folder_sync.scan_folder(str(kb)))
        assert manifest["last_sync"]


# ---------------------------------------------------------------------------
# Hybrid retrieval
# ---------------------------------------------------------------------------

class TestHybridRetrieval:
    @pytest.mark.asyncio
    async def test_finds_relevant_document(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        results = await retrieval.hybrid_search("who owns the widget service queue", limit=2)
        assert results[0]["expert"] == "sample-person"
        assert "combined_score" in results[0]

    @pytest.mark.asyncio
    async def test_expert_filter_and_exclusion(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        only = await retrieval.hybrid_search("widget", expert="decisions")
        assert {r["expert"] for r in only} == {"decisions"}
        doc_id = only[0]["document_id"]
        excluded = await retrieval.hybrid_search("widget", exclude_document_id=doc_id)
        assert all(r["document_id"] != doc_id for r in excluded)

    @pytest.mark.asyncio
    async def test_reranker_order_wins_when_enabled(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(config, "RERANK_ENABLED", True)

        async def scores(query, docs):
            return [1.0 if "event bus" in d else 0.0 for d in docs]
        monkeypatch.setattr("forge.core.reranker.rerank_scores", scores)
        results = await retrieval.hybrid_search("queue limit", limit=3)
        assert results[0]["expert"] == "decisions"
        assert results[0]["rerank_score"] == 1.0

    @pytest.mark.asyncio
    async def test_embedding_failure_returns_empty(self, monkeypatch):
        monkeypatch.setattr("forge.core.embeddings.get_embedding", AsyncMock(return_value=None))
        assert await retrieval.hybrid_search("x") == []

    def test_bm25_fusion_normalizes_scores(self):
        results = [
            {"text": "alpha beta", "score": 0.9},
            {"text": "widget widget queue", "score": 0.5},
        ]
        fused = retrieval._bm25_fuse("widget queue", results)
        assert all(0.0 <= r["combined_score"] <= 1.0 for r in fused)
        assert fused[0]["text"] == "widget widget queue" or fused[0]["score"] == 0.9


# ---------------------------------------------------------------------------
# Compare and judge
# ---------------------------------------------------------------------------

class TestCompareAndJudge:
    @pytest.mark.asyncio
    async def test_compare_cites_both_sides_and_persists(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={
            "relationship": "disagrees", "confidence": 0.8, "summary": "Different widget plans",
            "agreements": [], "disagreements": [{"a_says": "queue", "b_says": "event bus", "cites": ["A1", "B1", "Z9"]}],
        }))
        result = await analysis.compare_entities("alpha", "decisions", "widget queue", engine=engine, persist=True)
        assert result["relationship"] == "disagrees"
        assert result["evidence_a"][0]["expert"] == "alpha"
        assert result["evidence_b"][0]["expert"] == "decisions"
        cites = result["disagreements"][0]["citations"]
        assert [c["label"] for c in cites] == ["A1", "B1"]  # unknown Z9 dropped
        edge = engine.store.get_edge(result["edge_id"])
        assert edge.edge_type == EdgeType.contradicts
        assert len(edge.evidence) == 2

    @pytest.mark.asyncio
    async def test_compare_missing_side(self, kb, qdrant, engine, monkeypatch):
        llm = _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        result = await analysis.compare_entities("alpha", "nobody", "widget", engine=engine)
        assert result["relationship"] is None
        assert "nobody" in result["summary"]
        llm.assert_not_called()

    @pytest.mark.asyncio
    async def test_compare_low_confidence_not_persisted(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={
            "relationship": "agrees", "confidence": 0.2}))
        edges_before = engine.edge_count()
        result = await analysis.compare_entities("alpha", "decisions", "widget", engine=engine, persist=True)
        assert result["edge_id"] is None and engine.edge_count() == edges_before

    @pytest.mark.asyncio
    async def test_judge_supported_with_citations(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={
            "verdict": "supported", "confidence": 0.9, "explanation": "S1 says so", "supporting": ["S1"],
        }))
        result = await analysis.judge_claim("Sample Person owns widget")
        assert result["verdict"] == "supported"
        assert result["supporting"][0]["label"] == "S1"
        assert result["evidence"]

    @pytest.mark.asyncio
    async def test_judge_unknown_label_normalized(self, monkeypatch):
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={"verdict": "maybe"}))
        verdict = await analysis.judge_against_chunks("x", [{"text": "y"}])
        assert verdict["verdict"] == "insufficient"

    @pytest.mark.asyncio
    async def test_judge_no_evidence(self):
        verdict = await analysis.judge_against_chunks("x", [])
        assert verdict["verdict"] == "insufficient"

    @pytest.mark.asyncio
    async def test_judge_llm_down(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        result = await analysis.judge_claim("Sample owns widget")
        assert result["verdict"] is None and result["error"] == "llm unavailable"


# ---------------------------------------------------------------------------
# Claim-level contradictions
# ---------------------------------------------------------------------------

def _conflict_llm(subject="alpha cutover date"):
    async def classify(prompt, **kwargs):
        if "cutover" in prompt and "May" in prompt and "August" in prompt:
            return {"conflict": True, "confidence": 0.85, "subject": subject,
                    "claim_1": "cutover in August", "claim_2": "cutover in May",
                    "explanation": "different dates"}
        return {"conflict": False, "confidence": 0.9}
    return classify


class TestContradictions:
    @pytest.mark.asyncio
    async def test_changed_doc_conflict_detected_on_sync(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", _conflict_llm())
        (kb / "projects" / "alpha" / "status.md").write_text(
            "Status update: Alpha cutover is now scheduled for August 2026, queue limit unchanged.")
        summary = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=True,
                                                background_checks=False)

        assert len(summary["contradictions"]) == 1
        conflict = summary["contradictions"][0]
        assert conflict["subject"] == "alpha cutover date"
        assert {conflict["document_a"]["source"], conflict["document_b"]["source"]} == {
            "projects/alpha/status.md", "projects/alpha/plan.md"}

        found = engine.find_contradictions(topic="cutover")
        assert len(found) == 1
        edge = found[0].edge_a
        assert edge.metadata["kind"] == "claim"
        assert len(edge.evidence) == 2
        assert "cutover in August" in found[0].explanation

    @pytest.mark.asyncio
    async def test_same_conflict_not_duplicated(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        (kb / "projects" / "alpha" / "status.md").write_text("Alpha cutover is now August 2026.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", _conflict_llm())
        first = await analysis.scan_contradictions(engine, "alpha cutover")
        second = await analysis.scan_contradictions(engine, "alpha cutover")
        assert [c["new"] for c in first] == [True]
        assert [c["new"] for c in second] == [False]
        contradicts = engine.store.edges_df[engine.store.edges_df["edge_type"] == "contradicts"]
        assert len(contradicts) == 1

    @pytest.mark.asyncio
    async def test_no_conflict_no_edge(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        monkeypatch.setattr(llm_client, "classify_json", AsyncMock(return_value={"conflict": False}))
        assert await analysis.scan_contradictions(engine, "widget") == []
        assert engine.find_contradictions() == []

    @pytest.mark.asyncio
    async def test_llm_calls_bounded(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        for i in range(6):
            (kb / "projects" / "alpha" / f"n{i}.md").write_text(f"Alpha cutover queue widget note {i}.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        llm = AsyncMock(return_value={"conflict": False})
        monkeypatch.setattr(llm_client, "classify_json", llm)
        await analysis.scan_contradictions(engine, "alpha cutover", max_pairs=4)
        assert llm.call_count == 4


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

class TestNotes:
    @pytest.mark.asyncio
    async def test_add_note_persists_indexes_and_links(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        result = await notes.add_note(engine, "Alpha go-live slipped to September.", "alpha",
                                      entity_type="project", check_contradictions=False)
        assert result["stored"] is True and result["chunks"] == 1
        assert os.path.isfile(os.path.join(config.DATA_DIR, result["path"]))
        assert engine.get_entity("alpha").node_type == NodeType.project
        hits = await retrieval.hybrid_search("alpha go-live September", limit=1)
        assert hits[0]["source_type"] == "note"

    @pytest.mark.asyncio
    async def test_empty_note_rejected(self, engine):
        with pytest.raises(ValueError):
            await notes.add_note(engine, "   ", "alpha")

    @pytest.mark.asyncio
    async def test_invalid_entity_type_rejected(self, engine):
        with pytest.raises(ValueError):
            await notes.add_note(engine, "text", "alpha", entity_type="planet")


class TestOutageIsNotANegativeResult:
    """With the embedding server down, analysis must say so, not report 'nothing found'."""

    @pytest.fixture
    def embed_down(self, monkeypatch):
        monkeypatch.setattr("forge.core.embeddings.get_embedding", AsyncMock(return_value=None))

    @pytest.mark.asyncio
    async def test_judge_reports_outage(self, embed_down):
        result = await analysis.judge_claim("anything")
        assert result["verdict"] is None
        assert result["error"] == "embedding server unavailable"

    @pytest.mark.asyncio
    async def test_compare_reports_outage(self, embed_down, engine):
        result = await analysis.compare_entities("a", "b", "t", engine=engine)
        assert result["error"] == "embedding server unavailable"

    @pytest.mark.asyncio
    async def test_scan_raises(self, embed_down, engine):
        with pytest.raises(retrieval.RetrievalUnavailable):
            await analysis.scan_contradictions(engine, "t")


class TestDashboardEvents:
    @pytest.mark.asyncio
    async def test_sync_and_note_publish_events(self, kb, qdrant, engine, monkeypatch):
        from forge.api.routes import events
        _no_llm(monkeypatch)
        events._event_queue.clear()
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)  # no changes
        await notes.add_note(engine, "x update", "alpha", check_contradictions=False)
        types = [e["data"]["type"] for e in events._event_queue]
        assert types == ["folder", "note"]


class TestVersionLinks:
    """A newer version of a document supersedes the older one in the graph."""

    @staticmethod
    def _supersedes(engine, rel):
        from forge.graph.analysis import document_node_name
        node = engine.store.get_node_by_name(document_node_name({"source": rel}))
        return [e for e in engine.store.get_edges_for_node(node.id)
                if e.edge_type == EdgeType.supersedes and e.valid_to is None]

    @pytest.mark.asyncio
    async def test_newer_version_supersedes_older_and_deleting_it_undoes_that(
            self, kb, qdrant, engine, monkeypatch):
        from forge.core import versions
        _no_llm(monkeypatch)
        old, new = kb / "projects/alpha/spec_v1.1.md", kb / "projects/alpha/spec_v1.2.md"
        old.write_text("Spec text for the first version, with a price of 100.")
        new.write_text("Spec text for the second version, with a price of 120.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)

        edges = self._supersedes(engine, "projects/alpha/spec_v1.1.md")
        assert len(edges) == 1
        newer_node = engine.store.get_node(edges[0].source_id)
        assert newer_node.name == "doc: projects/alpha/spec_v1.2.md"
        assert versions.is_superseded("projects/alpha/spec_v1.1.md")

        before = [e.id for e in edges]
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert [e.id for e in self._supersedes(engine, "projects/alpha/spec_v1.1.md")] == before  # untouched

        new.unlink()
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert self._supersedes(engine, "projects/alpha/spec_v1.1.md") == []
        assert not versions.is_superseded("projects/alpha/spec_v1.1.md")

    @pytest.mark.asyncio
    async def test_a_version_added_in_between_moves_the_link_to_the_next_one_up(
            self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        d = kb / "projects/alpha"
        (d / "spec_v1.1.md").write_text("First version of the spec, price 100.")
        (d / "spec_v1.3.md").write_text("Third version of the spec, price 130.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        (d / "spec_v1.2.md").write_text("Second version of the spec, price 120.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)

        edges = self._supersedes(engine, "projects/alpha/spec_v1.1.md")
        assert [engine.store.get_node(e.source_id).name for e in edges
                if engine.store.get_node(e.target_id).name == "doc: projects/alpha/spec_v1.1.md"] == [
            "doc: projects/alpha/spec_v1.2.md"]

    @pytest.mark.asyncio
    async def test_a_hand_made_supersedes_edge_survives_a_sync(self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        (kb / "projects/alpha/spec.md").write_text("A spec about the launch plan.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        a = engine.add_entity("Old policy", NodeType.concept)
        b = engine.add_entity("New policy", NodeType.concept)
        manual = engine.add_edge(source_id=b.id, target_id=a.id, edge_type=EdgeType.supersedes,
                                 source=EdgeSource.manual)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        active = engine.store.get_edges_for_node(a.id)
        assert [e.id for e in active if e.valid_to is None and e.edge_type == EdgeType.supersedes] == [manual.id]

    @pytest.mark.asyncio
    async def test_a_failure_linking_versions_does_not_stop_the_sync_from_saving(
            self, kb, qdrant, engine, monkeypatch):
        _no_llm(monkeypatch)
        (kb / "projects/alpha/spec.md").write_text("A spec about the launch plan.")

        def boom(*a, **k):
            raise RuntimeError("graph write failed")
        monkeypatch.setattr(folder_sync, "_link_versions", boom)
        summary = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert summary["added"] >= 1
        assert any("graph write failed" in e["error"] for e in summary["errors"])
        assert "projects/alpha/spec.md" in folder_sync._load_manifest(config.KNOWLEDGE_MANIFEST)["files"]

    @pytest.mark.asyncio
    async def test_a_hand_made_supersedes_edge_between_documents_survives_a_sync(
            self, kb, qdrant, engine, monkeypatch):
        from forge.graph.analysis import document_node_name
        _no_llm(monkeypatch)
        (kb / "projects/alpha/plan.md").write_text("The launch plan, written in spring.")
        (kb / "projects/alpha/replan.md").write_text("The launch plan, rewritten in autumn.")
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        old = engine.store.get_node_by_name(document_node_name({"source": "projects/alpha/plan.md"}))
        new = engine.store.get_node_by_name(document_node_name({"source": "projects/alpha/replan.md"}))
        manual = engine.add_edge(source_id=new.id, target_id=old.id, edge_type=EdgeType.supersedes,
                                 source=EdgeSource.manual)
        await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False)
        assert [e.id for e in engine.store.get_edges_for_node(old.id)
                if e.edge_type == EdgeType.supersedes and e.valid_to is None] == [manual.id]

