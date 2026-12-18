"""Version awareness: which indexed documents have been replaced by a newer version."""
import pytest

from forge.core import retrieval, versions
from forge.guardrails.actions import sources_footer
from forge.layers.engine import _format_chunks


@pytest.fixture(autouse=True)
def _clean_registry():
    versions.refresh([])
    yield
    versions.refresh([])


class TestFindSuperseded:
    def test_a_lower_version_is_replaced_by_the_next_higher_one_across_folders(self):
        found = versions.find_superseded([
            "11192026/Proposal_Option_C_v1.10.pdf",
            "releases/c-v1.11/Proposal_Option_C_v1.11.docx",
            "releases/c-v1.12/Proposal_Option_C_v1.12.docx",
        ])
        assert found == {
            "11192026/Proposal_Option_C_v1.10.pdf": "releases/c-v1.11/Proposal_Option_C_v1.11.docx",
            "releases/c-v1.11/Proposal_Option_C_v1.11.docx": "releases/c-v1.12/Proposal_Option_C_v1.12.docx",
        }

    def test_versions_compare_as_numbers_not_text(self):
        assert versions.find_superseded(["a_v1.9.md", "a_v1.10.md"]) == {"a_v1.9.md": "a_v1.10.md"}

    def test_word_and_pdf_copies_of_one_version_do_not_replace_each_other(self):
        assert versions.find_superseded(["x/Plan_v2.docx", "x/Plan_v2.pdf"]) == {}

    def test_a_date_in_the_name_does_not_make_a_new_family(self):
        found = versions.find_superseded(["27_SOLUTION_v1.20_2026-11-19.md", "27_SOLUTION_v1.21_2026-11-24.md"])
        assert found == {"27_SOLUTION_v1.20_2026-11-19.md": "27_SOLUTION_v1.21_2026-11-24.md"}

    def test_files_without_a_version_or_of_other_documents_are_left_alone(self):
        assert versions.find_superseded(["README.md", "notes/plan.md", "a_v1.0.md", "b_v2.0.md"]) == {}

    def test_a_word_that_only_looks_like_a_version_is_not_one(self):
        assert versions.find_superseded(["guide_dev1.md", "guide_dev2.md", "avg1.md", "avg2.md"]) == {}


class TestSupersededPaths:
    def test_archive_style_folders_count_as_superseded(self):
        for path in ("archive/superseded/a.xlsx", "Archive/x.md", "docs/deprecated/y.md", "old/obsolete/z.md"):
            assert versions.is_superseded(path), path
        assert not versions.is_superseded("releases/x.md")
        assert not versions.is_superseded("archiver_notes.md")

    def test_a_newer_version_in_the_registry_supersedes(self):
        versions.refresh(["a_v1.0.md", "a_v1.1.md"])
        assert versions.is_superseded("a_v1.0.md")
        assert not versions.is_superseded("a_v1.1.md")

    def test_asking_for_a_version_by_number_keeps_it_current_for_that_question(self):
        versions.refresh(["a_v1.4.md", "a_v1.12.md"])
        assert not versions.is_superseded("a_v1.4.md", query="what did v1.4 say about price?")
        assert versions.is_superseded("a_v1.4.md", query="what did v1.40 say?")
        assert versions.is_superseded("a_v1.4.md", query="what is the price?")


def _hit(path, score, text):
    return {"id": path, "score": score, "text": text, "source": path, "expert": "x", "title": path}


async def _search(monkeypatch, hits, query="price", limit=2):
    monkeypatch.setattr(retrieval.qdrant_client, "search_vectors", lambda *a, **k: [dict(h) for h in hits])
    return await retrieval.hybrid_search(query, limit=limit, vector=[0.1], use_rerank=False)


HITS = [
    _hit("plan_v1.4.md", 0.9, "price is 45000 dollars"),
    _hit("plan_v1.12.md", 0.8, "price is 37700 dollars"),
    _hit("other.md", 0.7, "price list for other things"),
]


class TestSearchPrefersCurrent:
    @pytest.mark.asyncio
    async def test_a_superseded_document_is_left_out_when_enough_current_ones_match(self, monkeypatch):
        versions.refresh(["plan_v1.4.md", "plan_v1.12.md"])
        got = await _search(monkeypatch, HITS, limit=2)
        assert [r["source"] for r in got] == ["plan_v1.12.md", "other.md"]
        assert not any(r["superseded"] for r in got)

    @pytest.mark.asyncio
    async def test_it_fills_the_remaining_slots_and_is_flagged_and_last(self, monkeypatch):
        versions.refresh(["plan_v1.4.md", "plan_v1.12.md"])
        got = await _search(monkeypatch, HITS, limit=3)
        assert [r["source"] for r in got] == ["plan_v1.12.md", "other.md", "plan_v1.4.md"]
        assert [r["superseded"] for r in got] == [False, False, True]

    @pytest.mark.asyncio
    async def test_naming_the_version_in_the_question_asks_for_that_old_document(self, monkeypatch):
        versions.refresh(["plan_v1.4.md", "plan_v1.12.md"])
        got = await _search(monkeypatch, HITS, query="what price did v1.4 give?", limit=2)
        assert got[0]["source"] == "plan_v1.4.md" and got[0]["superseded"] is False

    @pytest.mark.asyncio
    async def test_archive_folders_are_demoted_without_any_registry(self, monkeypatch):
        hits = [_hit("archive/old.md", 0.9, "price is one"), _hit("now.md", 0.8, "price is two")]
        got = await _search(monkeypatch, hits, limit=1)
        assert [r["source"] for r in got] == ["now.md"]


class TestMarkSuperseded:
    def test_superseded_results_are_dropped_when_enough_current_ones_remain(self):
        versions.refresh(["plan_v1.4.md", "plan_v1.12.md"])
        rows = [_hit("plan_v1.4.md", 0.9, "a"), _hit("plan_v1.12.md", 0.8, "b"), _hit("o.md", 0.7, "c")]
        assert [r["source"] for r in retrieval._mark_superseded("q", rows, 2)] == ["plan_v1.12.md", "o.md"]
        assert [r["source"] for r in retrieval._mark_superseded("q", rows, 3)] == [
            "plan_v1.12.md", "o.md", "plan_v1.4.md"]


class TestSourceList:
    def test_a_superseded_source_is_marked_in_the_list(self):
        footer = sources_footer([{"source": "plan_v1.4.md", "superseded": True}, {"source": "plan_v1.12.md"}])
        assert footer == "\n\n[Sources]\n  - plan_v1.4.md (superseded)\n  - plan_v1.12.md"


class TestReviewFindings:
    def test_the_model_is_told_a_passage_comes_from_a_superseded_version(self):
        old, new = _hit("plan_v1.4.md", 0.9, "price is 45000"), _hit("plan_v1.12.md", 0.8, "price is 37700")
        old["superseded"] = True
        old_block, new_block = _format_chunks([old, new])
        assert "SUPERSEDED" in old_block.split("\n", 1)[0]
        assert "SUPERSEDED" not in new_block

    def test_web_addresses_are_never_treated_as_archive_folders(self):
        for url in ("https://blog.example.com/archive/2024/post", "https://x.com/deprecated/api"):
            assert not versions.is_superseded(url)

    def test_a_huge_number_after_v_in_a_question_does_not_crash(self):
        versions.refresh(["archive/a_v2.md", "a_v3.md"])
        assert versions.is_superseded("archive/a_v2.md", query="what about v" + "1" * 5000)

    def test_a_huge_number_in_a_file_name_is_not_a_version(self):
        assert versions.parse("plan_v" + "9" * 5000 + ".md") is None

    def test_an_archived_file_never_replaces_a_live_one(self):
        assert versions.find_superseded(["archive/Plan_v2.md", "Plan_v1.md"]) == {}
        assert not versions.is_superseded("Plan_v1.md")



class TestCurrentVersion:
    FILES = ["releases/c-v1.11/Proposal_v1.11.docx", "releases/c-v1.12/Proposal_v1.12.docx",
             "releases/c-v1.12/Proposal_v1.12.pdf", "notes/Other_v2.0.md", "notes/plain.md"]

    def test_the_newest_version_of_a_family_with_older_versions_is_current(self):
        versions.refresh(self.FILES)
        assert versions.is_current_version("releases/c-v1.12/Proposal_v1.12.docx")
        assert versions.is_current_version("releases/c-v1.12/Proposal_v1.12.pdf")  # the copy in another format too

    def test_old_versions_lone_versions_and_untagged_files_are_not(self):
        versions.refresh(self.FILES)
        assert not versions.is_current_version("releases/c-v1.11/Proposal_v1.11.docx")
        assert not versions.is_current_version("notes/Other_v2.0.md")   # nothing older to be newer than
        assert not versions.is_current_version("notes/plain.md")
        assert not versions.is_current_version("")
        assert not versions.is_current_version("https://example.com/Proposal_v1.12.docx")

    def test_an_archived_file_is_never_current(self):
        versions.refresh(self.FILES + ["archive/Proposal_v1.13.docx"])
        assert not versions.is_current_version("archive/Proposal_v1.13.docx")
        assert versions.is_current_version("releases/c-v1.12/Proposal_v1.12.docx")

    def test_reset_forgets_it(self):
        versions.refresh(self.FILES)
        versions.reset()
        assert not versions.is_current_version("releases/c-v1.12/Proposal_v1.12.docx")


class TestCurrentVersionInResults:
    def test_results_are_flagged_and_shown_marked(self):
        versions.refresh(["a/Plan_v1.1.md", "a/Plan_v1.2.md"])
        results = [{"source": "a/Plan_v1.2.md", "score": 0.5}, {"source": "a/Plan_v1.1.md", "score": 0.9}]
        marked = retrieval._mark_superseded("price", results, 8)
        assert [r["source"] for r in marked] == ["a/Plan_v1.2.md", "a/Plan_v1.1.md"]
        assert marked[0]["current_version"] is True and marked[1]["current_version"] is False
        header = _format_chunks([marked[0]])[0].split("\n")[0]
        assert "[CURRENT VERSION: the newest of several versions]" in header

    def test_the_current_version_is_shown_before_newer_dated_notes(self):
        notes = {"source": "notes/n.md", "modified_at": "2026-12-04T00:00:00+00:00"}
        plan = {"source": "a/Plan_v1.2.md", "modified_at": "2026-11-01T00:00:00+00:00", "current_version": True}
        assert [c["source"] for c in retrieval.newest_first([notes, plan])] == ["a/Plan_v1.2.md", "notes/n.md"]

    def test_the_instruction_says_a_current_version_outranks_notes_quoting_earlier_figures(self):
        from forge.layers.engine import _DEFAULT_IDENTITY
        text = _DEFAULT_IDENTITY
        assert "CURRENT VERSION" in text and "authoritative" in text


class TestNotesThatPredateTheCurrentVersion:
    def _results(self):
        versions.refresh(["rel/Plan_v1.1.md", "rel/Plan_v1.2.md"])
        return [
            {"source": "notes/before.md", "modified_at": "2026-11-10T00:00:00+00:00", "score": 0.9},
            {"source": "notes/after.md", "modified_at": "2026-12-01T00:00:00+00:00", "score": 0.8},
            {"source": "notes/undated.md", "score": 0.7},
            {"source": "rel/Plan_v1.2.md", "modified_at": "2026-11-23T00:00:00+00:00", "score": 0.5},
            {"source": "rel/Other_v2.0.md", "modified_at": "2026-11-01T00:00:00+00:00", "score": 0.4},
        ]

    def test_an_unversioned_note_older_than_the_current_version_is_flagged_and_ordered_after(self):
        marked = retrieval._mark_superseded("price", self._results(), 8)
        flags = {r["source"]: r["predates_current_version"] for r in marked}
        assert flags == {"notes/before.md": True, "notes/after.md": False, "notes/undated.md": False,
                         "rel/Plan_v1.2.md": False, "rel/Other_v2.0.md": True}
        assert [r["source"] for r in marked][-2:] == ["notes/before.md", "rel/Other_v2.0.md"]

    def test_nothing_is_flagged_when_no_current_version_was_retrieved(self):
        versions.refresh(["rel/Plan_v1.1.md", "rel/Plan_v1.2.md"])
        marked = retrieval._mark_superseded("price", [{"source": "notes/a.md", "modified_at": "2020-01-01"}], 8)
        assert marked[0]["predates_current_version"] is False

    def test_flagged_notes_are_dropped_when_enough_other_passages_match(self):
        marked = retrieval._mark_superseded("price", self._results(), 3)
        assert [r["source"] for r in marked] == ["notes/after.md", "notes/undated.md", "rel/Plan_v1.2.md"]

    def test_a_question_naming_a_version_keeps_the_notes_in_place(self):
        marked = retrieval._mark_superseded("what did v1.1 say", self._results(), 8)
        assert not any(r["predates_current_version"] for r in marked)

    def test_the_header_says_the_passage_predates_the_current_version(self):
        marked = retrieval._mark_superseded("price", self._results(), 8)
        before = next(r for r in marked if r["source"] == "notes/before.md")
        header = _format_chunks([before])[0].split("\n")[0]
        assert "[PREDATES THE CURRENT VERSION: may quote earlier figures]" in header

    def test_newest_first_keeps_flagged_notes_after_current_ones_whatever_their_date(self):
        flagged = {"source": "n.md", "modified_at": "2026-12-04T00:00:00+00:00", "predates_current_version": True}
        plain = {"source": "p.md", "modified_at": "2026-01-01T00:00:00+00:00"}
        assert [c["source"] for c in retrieval.newest_first([flagged, plain])] == ["p.md", "n.md"]


class TestPredatingEdgeCases:
    def _marked(self, extra, query="price", limit=8):
        versions.refresh(["rel/Plan_v1.1.md", "rel/Plan_v1.2.md", "rel/Plan_v1.2.pdf"])
        base = [{"source": "rel/Plan_v1.2.md", "modified_at": "2026-11-20T00:00:00+00:00"},
                {"source": "rel/Plan_v1.2.pdf", "modified_at": "2026-11-23T00:00:00+00:00"}]
        return {r["source"]: r for r in retrieval._mark_superseded(query, base + extra, limit)}

    def test_two_copies_of_the_current_version_do_not_flag_each_other(self):
        got = self._marked([])
        assert not got["rel/Plan_v1.2.md"]["predates_current_version"]
        assert not got["rel/Plan_v1.2.pdf"]["predates_current_version"]

    def test_the_newest_current_copy_is_the_reference(self):
        got = self._marked([{"source": "n/between.md", "modified_at": "2026-11-21T00:00:00+00:00"}])
        assert got["n/between.md"]["predates_current_version"] is True

    def test_an_old_version_is_superseded_not_also_flagged_as_predating(self):
        got = self._marked([{"source": "rel/Plan_v1.1.md", "modified_at": "2026-11-01T00:00:00+00:00"}])
        assert got["rel/Plan_v1.1.md"]["superseded"] is True
        assert got["rel/Plan_v1.1.md"]["predates_current_version"] is False

    def test_web_pages_are_never_flagged(self):
        got = self._marked([{"source": "https://example.com/p", "modified_at": "2020-01-01T00:00:00+00:00"}])
        assert got["https://example.com/p"]["predates_current_version"] is False


class TestPredatingThroughHybridSearch:
    HITS = [
        {**_hit("notes/old.md", 0.9, "price was 46200"), "modified_at": "2026-11-10T00:00:00+00:00"},
        {**_hit("rel/Plan_v1.2.md", 0.5, "price is 37700"), "modified_at": "2026-11-23T00:00:00+00:00"},
        {**_hit("rel/Plan_v1.1.md", 0.4, "price is 45000"), "modified_at": "2026-11-01T00:00:00+00:00"},
    ]

    @pytest.mark.asyncio
    async def test_rerank_gets_every_candidate_and_stale_ones_end_last(self, monkeypatch):
        versions.refresh(["rel/Plan_v1.1.md", "rel/Plan_v1.2.md"])
        monkeypatch.setattr(retrieval.qdrant_client, "search_vectors", lambda *a, **k: [dict(h) for h in self.HITS])
        seen = {}

        async def fake_rerank(query, results, top_k):
            seen["top_k"] = top_k
            return list(reversed(results))  # puts the stale ones first, as a bad reranker might
        monkeypatch.setattr(retrieval.reranker, "rerank", fake_rerank)
        got = await retrieval.hybrid_search("price", limit=2, vector=[0.1], use_rerank=True)
        assert seen["top_k"] == 3  # all candidates, so a current document cannot be pushed out
        assert got[0]["source"] == "rel/Plan_v1.2.md"

    @pytest.mark.asyncio
    async def test_rerank_keeps_all_candidates_when_only_a_predating_note_is_stale(self, monkeypatch):
        versions.refresh(["rel/Plan_v1.1.md", "rel/Plan_v1.2.md"])
        hits = self.HITS[:2] + [{**_hit("notes/other.md", 0.3, "other"), "modified_at": "2026-11-11T00:00:00+00:00"}]
        monkeypatch.setattr(retrieval.qdrant_client, "search_vectors", lambda *a, **k: [dict(h) for h in hits])
        seen = {}

        async def fake_rerank(query, results, top_k):
            seen["top_k"] = top_k
            return results
        monkeypatch.setattr(retrieval.reranker, "rerank", fake_rerank)
        await retrieval.hybrid_search("price", limit=2, vector=[0.1], use_rerank=True)
        assert seen["top_k"] == 3


class TestCapPerDocument:
    HITS = [_hit("g/a.xlsx", 0.9, "row 1"), _hit("g/a.xlsx", 0.8, "row 2"), _hit("g/a.xlsx", 0.7, "row 3"),
            _hit("g/b.docx", 0.6, "b one"), _hit("g/b.pdf", 0.5, "b two"), _hit("g/c.md", 0.4, "c one"),
            _hit("g/d.md", 0.3, "d one")]

    def test_no_cap_keeps_the_order_and_just_cuts_to_the_limit(self):
        got = retrieval.cap_per_document(self.HITS, per_document=0, limit=4)
        assert [r["text"] for r in got] == ["row 1", "row 2", "row 3", "b one"]

    def test_a_document_gives_at_most_the_cap_and_the_pdf_and_docx_of_one_file_count_as_one(self):
        got = retrieval.cap_per_document(self.HITS, per_document=2, limit=5)
        assert [r["text"] for r in got] == ["row 1", "row 2", "b one", "b two", "c one"]

    def test_when_too_few_documents_remain_the_cut_passages_fill_the_limit_after_the_others(self):
        got = retrieval.cap_per_document(self.HITS[:4], per_document=1, limit=4)
        assert [r["text"] for r in got] == ["row 1", "b one", "row 2", "row 3"]

    def test_the_input_is_not_changed(self):
        before = [dict(r) for r in self.HITS]
        retrieval.cap_per_document(self.HITS, per_document=1, limit=3)
        assert self.HITS == before

    @pytest.mark.asyncio
    async def test_hybrid_search_applies_the_cap_only_when_asked(self, monkeypatch):
        monkeypatch.setattr(retrieval.qdrant_client, "search_vectors", lambda *a, **k: [dict(h) for h in self.HITS])
        capped = await retrieval.hybrid_search("row", limit=4, vector=[0.1], use_rerank=False, per_document=1)
        plain = await retrieval.hybrid_search("row", limit=4, vector=[0.1], use_rerank=False)
        assert [r["source"] for r in capped] == ["g/a.xlsx", "g/b.docx", "g/c.md", "g/d.md"]
        assert [r["source"] for r in plain][:3] == ["g/a.xlsx", "g/a.xlsx", "g/a.xlsx"]


class TestCapKeepsStalePassagesLast:
    def test_a_current_passage_over_the_cap_still_comes_before_a_stale_one(self):
        hits = [_hit("cur/a.md", 0.9, "A1"), _hit("cur/a.md", 0.8, "A2"),
                {**_hit("old/b.md", 0.7, "B"), "superseded": True}]
        got = retrieval.cap_per_document(hits, per_document=1, limit=2)
        assert [r["text"] for r in got] == ["A1", "A2"]

    def test_stale_passages_follow_every_current_one_and_are_capped_among_themselves(self):
        hits = [_hit("cur/a.md", 0.9, "A1"), {**_hit("old/b.md", 0.8, "B1"), "predates_current_version": True},
                {**_hit("old/b.md", 0.7, "B2"), "predates_current_version": True}, _hit("cur/c.md", 0.6, "C1")]
        got = retrieval.cap_per_document(hits, per_document=1, limit=4)
        assert [r["text"] for r in got] == ["A1", "C1", "B1", "B2"]
