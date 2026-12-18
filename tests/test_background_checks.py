"""Contradiction checks that run in the background, one document at a time, saving after each."""
import asyncio
import json

import pytest

import forge.config as config
from forge.core import llm_client
from forge.graph import analysis
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore
from forge.ingest import folder_sync
from tests.fakes import FakeQdrant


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
    for name, text in {"a.md": "Alpha cutover is in May 2026.", "b.md": "Beta cutover is in June 2026.",
                       "c.md": "Gamma cutover is in July 2026."}.items():
        (root / "projects" / "alpha" / name).write_text(text)
    monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    return root


@pytest.fixture(autouse=True)
def _reset_checks():
    folder_sync._reset_checks()
    yield
    folder_sync._reset_checks()


def _manifest(tmp_path):
    return json.loads((tmp_path / "manifest.json").read_text())["files"]


def _pending(tmp_path):
    return sorted(k for k, v in _manifest(tmp_path).items() if v.get("check_pending"))


def _record_checks(monkeypatch, tmp_path, seen, fail=None):
    """Replace the document check; record which documents were checked and how many were still pending."""
    async def fake(engine, document_id, stale=frozenset(), **kw):
        seen.append((document_id, len(_pending(tmp_path))))
        if fail:
            raise fail
        return []
    monkeypatch.setattr(analysis, "check_document_contradictions", fake)


async def _sync(engine, kb, **kw):
    return await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=True, **kw)


class TestBackground:
    @pytest.mark.asyncio
    async def test_the_sync_returns_before_any_check_and_the_checks_finish_later(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        summary = await _sync(engine, kb, background_checks=True)
        assert summary["added"] == 3 and summary["checks"] == {"background": True, "pending": 3}
        assert seen == []                                   # nothing was checked inside the sync
        await folder_sync.wait_for_checks()
        assert len(seen) == 3 and _pending(tmp_path) == []
        state = folder_sync.checks_state()
        assert (state["running"], state["checked"], state["failed"]) == (False, 3, 0)

    @pytest.mark.asyncio
    async def test_the_manifest_is_saved_after_each_document(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert [pending for _, pending in seen] == [3, 2, 1]   # each earlier check was already saved

    @pytest.mark.asyncio
    async def test_inline_checks_also_save_after_each_document(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        summary = await _sync(engine, kb, background_checks=False)
        assert [pending for _, pending in seen] == [3, 2, 1] and "checks" not in summary
        assert _pending(tmp_path) == []

    @pytest.mark.asyncio
    async def test_found_contradictions_are_counted_and_stored(self, kb, qdrant, engine, tmp_path, monkeypatch):
        async def classify(prompt, **kw):
            if "May" in prompt and "June" in prompt:
                return {"conflict": True, "confidence": 0.9, "subject": "cutover", "claim_1": "May",
                        "claim_2": "June", "explanation": "dates differ"}
            return {"conflict": False, "confidence": 0.9}
        monkeypatch.setattr(llm_client, "classify_json", classify)
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert folder_sync.checks_state()["contradictions"] >= 1
        assert engine.find_contradictions(topic="cutover")

    @pytest.mark.asyncio
    async def test_a_sync_waits_for_one_document_not_for_the_whole_backlog(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        gate, entered = asyncio.Event(), asyncio.Event()
        calls, new_file_known = [], []

        async def fake(engine, document_id, stale=frozenset(), **kw):
            calls.append(document_id)
            new_file_known.append("projects/alpha/d.md" in _manifest(tmp_path))
            entered.set()
            if len(calls) == 1:
                await gate.wait()
            return []
        monkeypatch.setattr(analysis, "check_document_contradictions", fake)
        await _sync(engine, kb, background_checks=True)
        await asyncio.wait_for(entered.wait(), 5)
        (kb / "projects" / "alpha" / "d.md").write_text("Delta cutover is in August 2026.")
        second = asyncio.create_task(_sync(engine, kb, background_checks=True))
        await asyncio.sleep(0.05)
        assert not second.done()                             # held up by the check in progress
        gate.set()
        summary = await asyncio.wait_for(second, 5)
        assert summary["added"] == 1
        await folder_sync.wait_for_checks()
        assert len(calls) == 4 and _pending(tmp_path) == []
        # the sync took its turn right after the first document, before the second was checked
        assert new_file_known[:2] == [False, True]

    @pytest.mark.asyncio
    async def test_only_one_worker_runs_at_a_time(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert len(seen) == 3                                # no document checked twice

    @pytest.mark.asyncio
    async def test_a_document_deleted_while_waiting_is_not_checked(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)
        (kb / "projects" / "alpha" / "c.md").unlink()
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert "projects/alpha/c.md" not in _manifest(tmp_path)
        assert [d for d, _ in seen] == [_manifest(tmp_path)[r]["document_id"] for r in
                                        ("projects/alpha/a.md", "projects/alpha/b.md")]

    @pytest.mark.asyncio
    async def test_a_document_changed_while_the_worker_runs_is_checked_again(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        gate = asyncio.Event()
        seen = []

        async def slow(engine, document_id, stale=frozenset(), **kw):
            seen.append(document_id)
            await gate.wait()
            return []
        monkeypatch.setattr(analysis, "check_document_contradictions", slow)
        await _sync(engine, kb, background_checks=True)
        await asyncio.sleep(0.01)                            # the worker is inside its first check
        (kb / "projects" / "alpha" / "a.md").write_text("Alpha cutover moved to the winter of 2027, again.")
        second = asyncio.create_task(_sync(engine, kb, background_checks=True))
        await asyncio.sleep(0.01)                            # the sync waits for the document in hand
        gate.set()
        await second
        await folder_sync.wait_for_checks()
        a_id = _manifest(tmp_path)["projects/alpha/a.md"]["document_id"]
        assert seen.count(a_id) == 2                         # checked once before the change, once after
        assert _pending(tmp_path) == [] and folder_sync.checks_state()["running"] is False

    @pytest.mark.asyncio
    async def test_the_status_says_running_as_soon_as_the_worker_is_started(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)
        assert folder_sync.checks_state()["running"] is True   # before the worker's first turn
        await folder_sync.wait_for_checks()

    @pytest.mark.asyncio
    async def test_an_outage_stops_the_worker_keeps_documents_pending_and_is_reported(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        (kb / "projects" / "alpha" / "d.md").write_text("Delta cutover is in August 2026.")
        seen = []
        _record_checks(monkeypatch, tmp_path, seen, fail=RuntimeError("model down"))
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert len(seen) == 3                                # stops after three failed documents in a row
        assert len(_pending(tmp_path)) == 4
        state = folder_sync.checks_state()
        assert state["running"] is False and state["failed"] == 3 and "keep failing" in state["last_error"]
        seen.clear()
        _record_checks(monkeypatch, tmp_path, seen)          # the model is back; the next sync resumes
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert len(seen) == 4 and _pending(tmp_path) == []

    @pytest.mark.asyncio
    async def test_checks_off_means_no_worker_and_documents_stay_unflagged(
            self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        summary = await folder_sync.sync_folder(engine, root=str(kb), check_contradictions=False,
                                                background_checks=True)
        await folder_sync.wait_for_checks()
        assert seen == [] and "checks" not in summary

    @pytest.mark.asyncio
    async def test_the_setting_chooses_the_default(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        monkeypatch.setattr(config, "CONTRADICTION_CHECK_BACKGROUND", False)
        summary = await _sync(engine, kb)
        assert "checks" not in summary and len(seen) == 3
        monkeypatch.setattr(config, "CONTRADICTION_CHECK_BACKGROUND", True)
        (kb / "projects" / "alpha" / "e.md").write_text("Epsilon cutover is in September 2026.")
        summary = await _sync(engine, kb)
        assert summary["checks"]["background"] is True
        await folder_sync.wait_for_checks()


class TestStatusEndpoint:
    def test_status_reports_the_checks(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock, patch

        from fastapi.testclient import TestClient
        monkeypatch.setattr(config, "KNOWLEDGE_MANIFEST", str(tmp_path / "m.json"))
        (tmp_path / "m.json").write_text(json.dumps({"files": {
            "a.md": {"sha256": "x", "check_pending": True}, "b.md": {"sha256": "y"}}}))
        engine = MagicMock()
        engine.node_count.return_value = 0
        engine.edge_count.return_value = 0
        with patch("forge.api.main.GraphStore"), patch("forge.api.main.GraphEngine", return_value=engine), \
                patch("forge.api.main.GuardrailsEngine"), patch("forge.api.main.start_scheduler"), \
                patch("forge.api.main.stop_scheduler"):
            from forge.api.main import app
            with TestClient(app) as client:
                data = client.get("/api/ingest/folder/status").json()
        assert data["contradiction_checks"]["pending"] == 1
        assert data["contradiction_checks"]["running"] is False


class TestEachDocumentOncePerRun:
    @pytest.mark.asyncio
    async def test_a_partly_failed_check_is_not_retried_in_a_loop(self, kb, qdrant, engine, tmp_path, monkeypatch):
        calls = []

        async def partly(engine, document_id, stale=frozenset(), **kw):
            calls.append(document_id)
            raise analysis.ContradictionCheckIncomplete([], unchecked=1, total=4)  # some pairs were checked
        monkeypatch.setattr(analysis, "check_document_contradictions", partly)
        await _sync(engine, kb, background_checks=True)
        await asyncio.wait_for(folder_sync.wait_for_checks(), 10)
        assert len(calls) == 3 and len(set(calls)) == 3      # each document once, then the worker stops
        assert len(_pending(tmp_path)) == 3                  # still pending: the next sync tries again
        assert folder_sync.checks_state()["failed"] == 3
        await _sync(engine, kb, background_checks=True)      # the next sync retries them
        await asyncio.wait_for(folder_sync.wait_for_checks(), 10)
        assert len(calls) == 6


class TestWhatTheWorkerDoesBetweenDocuments:
    @pytest.mark.asyncio
    async def test_the_graph_is_saved_after_every_document(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)
        saves = []
        real = engine.store.save
        monkeypatch.setattr(engine.store, "save", lambda: (saves.append(1), real())[1])
        await folder_sync.wait_for_checks()
        assert len(saves) == 3

    @pytest.mark.asyncio
    async def test_partial_failures_are_not_an_outage(self, kb, qdrant, engine, tmp_path, monkeypatch):
        for n in "def":
            (kb / "projects" / "alpha" / f"{n}.md").write_text(f"{n.upper()} cutover is in the autumn of 2026.")
        calls = []

        async def partly(engine, document_id, stale=frozenset(), **kw):
            calls.append(document_id)
            raise analysis.ContradictionCheckIncomplete([], unchecked=1, total=4)
        monkeypatch.setattr(analysis, "check_document_contradictions", partly)
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert len(calls) == 6                                # none of the six stops the run

    @pytest.mark.asyncio
    async def test_a_second_sync_does_not_start_a_second_worker(self, kb, qdrant, engine, tmp_path, monkeypatch):
        gate = asyncio.Event()

        async def slow(engine, document_id, stale=frozenset(), **kw):
            await gate.wait()
            return []
        monkeypatch.setattr(analysis, "check_document_contradictions", slow)
        await _sync(engine, kb, background_checks=True)
        first = folder_sync._check_task
        await asyncio.sleep(0.01)
        second_sync = asyncio.create_task(_sync(engine, kb, background_checks=True))
        gate.set()
        await second_sync
        assert folder_sync._check_task is first
        await folder_sync.wait_for_checks()
        assert folder_sync.checks_state()["checked"] == 3

    @pytest.mark.asyncio
    async def test_other_tasks_run_between_documents(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        ticks = []

        async def ticker():
            while len(seen) < 3:
                ticks.append(len(seen))
                await asyncio.sleep(0)
        tick = asyncio.create_task(ticker())
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        await tick
        assert sorted(set(ticks)) == [0, 1, 2]                # it got a turn after each document

    @pytest.mark.asyncio
    async def test_an_expired_contradiction_reloads_the_graph(self, kb, qdrant, engine, tmp_path, monkeypatch):
        from forge.graph.models import EdgeSource, EdgeType
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=False)
        a = engine.store.get_node_by_name("doc: projects/alpha/a.md")
        b = engine.store.get_node_by_name("doc: projects/alpha/b.md")
        edge = engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.contradicts,
                               source=EdgeSource.auto_discovered, metadata={"topic": "cutover"})
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        manifest["files"]["projects/alpha/a.md"].update(check_pending=True, stale_edges=[edge.id])
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        reloads = []
        real = engine.force_reload
        monkeypatch.setattr(engine, "force_reload", lambda: (reloads.append(1), real())[1])
        await _sync(engine, kb, background_checks=True)
        await folder_sync.wait_for_checks()
        assert reloads == [1]
        # after a real reload from disk the edge is still expired, so the save came first
        assert engine.store.edges_df.set_index("id").loc[edge.id, "valid_to"]

    @pytest.mark.asyncio
    async def test_a_save_failure_stops_the_worker_and_is_reported(self, kb, qdrant, engine, tmp_path, monkeypatch):
        seen = []
        _record_checks(monkeypatch, tmp_path, seen)
        await _sync(engine, kb, background_checks=True)

        def broken():
            raise OSError("disk full")
        monkeypatch.setattr(engine.store, "save", broken)
        await folder_sync.wait_for_checks()                   # does not raise
        state = folder_sync.checks_state()
        assert state["running"] is False and "OSError: disk full" in state["last_error"]
