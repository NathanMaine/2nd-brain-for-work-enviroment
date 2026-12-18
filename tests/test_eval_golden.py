"""Golden question harness: question sets, set verification against the files, scoring, reports."""
import json

import pytest

from forge.eval import golden


def _q(**over):
    base = {"id": "q1", "question": "What is the price?", "expected_sources": ["plan_v2.md"],
            "expected_facts": ["$12,300"]}
    return {**base, **over}


def _write(tmp_path, lines, name="set.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


class TestLoadSet:
    def test_reads_json_lines_and_skips_blank_and_comment_lines(self, tmp_path):
        path = _write(tmp_path, ["# a comment", "", json.dumps(_q()), json.dumps(_q(id="q2"))])
        assert [q.id for q in golden.load_set(path)] == ["q1", "q2"]

    def test_defaults(self, tmp_path):
        q = golden.load_set(_write(tmp_path, [json.dumps(_q())]))[0]
        assert q.category == "lookup" and q.forbidden_sources == [] and q.forbidden_facts == []

    @pytest.mark.parametrize("bad,needle", [
        ("{not json", "line 1"),
        (json.dumps(_q(id="")), "line 1"),
        (json.dumps(_q(question="  ")), "line 1"),
        (json.dumps(_q(category="vibes")), "line 1"),
        (json.dumps({"id": "x", "question": "q"}), "expected_sources or expected_facts"),
    ])
    def test_a_bad_line_names_its_line_number(self, tmp_path, bad, needle):
        with pytest.raises(ValueError, match=needle):
            golden.load_set(_write(tmp_path, [bad]))

    def test_duplicate_ids_are_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="duplicate id q1"):
            golden.load_set(_write(tmp_path, [json.dumps(_q()), json.dumps(_q())]))

    def test_an_empty_set_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="no questions"):
            golden.load_set(_write(tmp_path, ["# nothing"]))


class TestNormalise:
    def test_case_space_dashes_and_quotes_are_ignored(self):
        assert golden.norm("  Year ONE \u2014 $12,300\u2013$14,700 \u201cfixed\u201d ") == \
            golden.norm("year one - $12,300-$14,700 \"fixed\"")


def _kb(tmp_path):
    (tmp_path / "plan_v2.md").write_text("Year one costs $12,300 to $14,700.\nHardware: three Mac minis.")
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "plan_v1.md").write_text("Year one costs $19,000. Hardware: two Mac minis.")
    return tmp_path


class TestVerifySet:
    def _verify(self, tmp_path, **over):
        qs = golden.load_set(_write(tmp_path, [json.dumps(_q(**over))]))
        return golden.verify_set(qs, str(_kb(tmp_path)))

    def test_a_set_that_matches_the_files_has_no_problems(self, tmp_path):
        assert self._verify(tmp_path, forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["$19,000"]) == []

    def test_a_missing_expected_source_is_reported(self, tmp_path):
        assert any("nope.md" in p and "not found" in p
                   for p in self._verify(tmp_path, expected_sources=["nope.md"]))

    def test_a_fact_not_in_any_expected_source_is_reported(self, tmp_path):
        assert any("$99,999" in p for p in self._verify(tmp_path, expected_facts=["$99,999"]))

    def test_a_fact_can_come_from_any_of_the_expected_sources(self, tmp_path):
        assert self._verify(tmp_path, expected_sources=["plan_v2.md", "archive/plan_v1.md"],
                            expected_facts=["$12,300", "$19,000"]) == []

    def test_a_forbidden_fact_must_appear_in_a_forbidden_source_or_the_check_proves_nothing(self, tmp_path):
        problems = self._verify(tmp_path, forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["$12"])
        assert any("$12" in p and "forbidden" in p for p in problems)

    def test_a_forbidden_fact_that_is_also_in_an_expected_source_is_reported(self, tmp_path):
        problems = self._verify(tmp_path, forbidden_facts=["$12,300"])
        assert any("$12,300" in p and "also" in p for p in problems)

    def test_an_unreadable_file_is_a_problem_not_a_crash(self, tmp_path):
        (tmp_path / "bad.docx").write_bytes(b"not a docx")
        assert any("bad.docx" in p for p in self._verify(tmp_path, expected_sources=["bad.docx"], expected_facts=[]))


class TestScoreSearch:
    RESULTS = [{"source": "other.md", "text": "nothing here"},
               {"source": "plan_v2.md", "text": "Year one costs $12,300 to $14,700."},
               {"source": "archive/plan_v1.md", "text": "Year one costs $19,000."}]

    def test_rank_hit_facts_and_forbidden(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"]))
        s = golden.score_search(q, self.RESULTS, k=3)
        assert (s["hit"], s["rank"], s["facts_missing"], s["forbidden_sources"]) == \
            (True, 2, [], ["archive/plan_v1.md"])

    def test_only_the_top_k_count(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"]))
        s = golden.score_search(q, self.RESULTS, k=1)
        assert (s["hit"], s["rank"], s["forbidden_sources"]) == (False, None, [])
        assert s["facts_missing"] == ["$12,300"]

    def test_a_question_with_only_facts_passes_on_facts(self):
        q = golden.Question(**_q(expected_sources=[]))
        assert golden.score_search(q, self.RESULTS, k=3)["hit"] is True


class TestScoreAnswer:
    def test_facts_forbidden_facts_and_listed_sources(self):
        q = golden.Question(**_q(forbidden_facts=["$19,000"]))
        answer = "It is $12,300 to $14,700.\n\n[Sources]\n  - plan_v2.md\n  - archive/plan_v1.md (superseded)"
        s = golden.score_answer(q, answer)
        assert s["facts_missing"] == [] and s["forbidden_facts"] == [] and s["source_hit"] is True
        assert s["superseded_listed"] == ["archive/plan_v1.md"]

    def test_the_old_figure_in_the_answer_is_caught(self):
        q = golden.Question(**_q(forbidden_facts=["$19,000"]))
        s = golden.score_answer(q, "The price is $19,000.")
        assert s["forbidden_facts"] == ["$19,000"] and s["facts_missing"] == ["$12,300"]

    def test_an_old_source_listed_without_the_mark_is_caught(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"]))
        unmarked = golden.score_answer(q, "x\n\n[Sources]\n  - plan_v2.md\n  - archive/plan_v1.md\n")
        marked = golden.score_answer(q, "x\n\n[Sources]\n  - plan_v2.md\n  - archive/plan_v1.md (superseded)\n")
        assert unmarked["forbidden_unmarked"] == ["archive/plan_v1.md"]
        assert marked["forbidden_unmarked"] == []

    def test_the_report_names_an_unmarked_old_source(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"]))
        report = golden.run([q], mode="chat", chat=lambda _: "It is $12,300.\n\n[Sources]\n  - plan_v2.md\n  - archive/plan_v1.md\n")
        assert report["summary"]["chat"]["forbidden_unmarked"] == 1
        assert "old source listed without the mark: archive/plan_v1.md" in golden.format_report(report)

    def test_text_in_the_sources_list_is_not_part_of_the_answer(self):
        q = golden.Question(**_q(forbidden_facts=["$19,000"], expected_facts=["$12,300"]))
        s = golden.score_answer(q, "No figure given.\n\n[Sources]\n  - quotes/$19,000_and_$12,300.md\n")
        assert s["forbidden_facts"] == [] and s["facts_missing"] == ["$12,300"]

    def test_a_failed_chat_call_is_a_miss_not_a_pass(self):
        q = golden.Question(**_q())

        def boom(_):
            raise TimeoutError("slow")
        a = golden.run([q], mode="chat", chat=boom)["results"][0]["chat"]
        assert a["source_hit"] is False and a["facts_missing"] == ["$12,300"] and "TimeoutError" in a["error"]

    def test_parse_sources(self):
        assert golden.parse_sources("x\n\n[Sources]\n  - a.md\n  - b/c.pdf (superseded)\n") == [
            ("a.md", False), ("b/c.pdf", True)]
        assert golden.parse_sources("no list") == []


class TestRun:
    def _set(self, tmp_path):
        return golden.load_set(_write(tmp_path, [
            json.dumps(_q()),
            json.dumps(_q(id="q2", question="What price applies now?", category="version", expected_sources=["plan_v2.md"], expected_facts=["$12,300"],
                          forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["$19,000"]))]))

    def test_search_mode_report(self, tmp_path):
        def fetch(question, k):
            return TestScoreSearch.RESULTS
        report = golden.run(self._set(tmp_path), mode="search", k=3, search=fetch)
        s = report["summary"]["search"]
        assert (s["questions"], s["hit_rate"], s["fact_rate"], s["mrr"]) == (2, 1.0, 1.0, 0.5)
        # only the version question forbids anything, and that source does appear in the top 3
        assert (s["forbidden_questions"], s["forbidden_rate"]) == (1, 1.0)
        assert report["summary"]["search"]["by_category"]["version"]["questions"] == 1

    def test_a_search_error_counts_as_a_miss_and_is_listed(self, tmp_path):
        def fetch(question, k):
            raise OSError("connection refused")
        report = golden.run(self._set(tmp_path), mode="search", k=3, search=fetch)
        assert report["summary"]["search"]["hit_rate"] == 0.0
        assert report["results"][0]["search"]["error"].startswith("OSError")

    def test_chat_and_review_modes_use_their_own_callers(self, tmp_path):
        calls = []

        def chat(question):
            calls.append(("chat", question))
            return "The price is $12,300.\n\n[Sources]\n  - plan_v2.md"

        def review(question):
            calls.append(("review", question))
            return "The price is $19,000."
        report = golden.run(self._set(tmp_path), mode="all", k=3, search=lambda q, k: [], chat=chat, review=review,
                            review_categories={"version"})
        assert [c for c in calls if c[0] == "review"] == [("review", "What price applies now?")]  # q1 is a lookup
        assert report["summary"]["chat"]["fact_rate"] == 1.0
        assert report["summary"]["review"]["forbidden_fact_rate"] == 1.0

    def test_text_summary_names_each_mode_and_lists_failures(self, tmp_path):
        report = golden.run(self._set(tmp_path), mode="search", k=3, search=lambda q, k: [])
        text = golden.format_report(report)
        assert "search" in text and "hit rate" in text and "q1" in text and "MISS" in text


class TestCli:
    def test_verify_exit_code(self, tmp_path):
        kb = _kb(tmp_path / "kb") if (tmp_path / "kb").mkdir() is None else None
        good = _write(tmp_path, [json.dumps(_q())], "good.jsonl")
        bad = _write(tmp_path, [json.dumps(_q(expected_facts=["$1"]))], "bad.jsonl")
        assert golden.main(["verify", "--set", good, "--knowledge-dir", str(kb)]) == 0
        assert golden.main(["verify", "--set", bad, "--knowledge-dir", str(kb)]) == 1

    def test_a_missing_set_file_is_a_clear_error(self, tmp_path, capsys):
        assert golden.main(["verify", "--set", str(tmp_path / "none.jsonl"), "--knowledge-dir", str(tmp_path)]) == 2
        assert "none.jsonl" in capsys.readouterr().err


class TestReviewerFindings:
    def test_blank_facts_and_sources_are_rejected(self, tmp_path):
        for field in ("expected_facts", "forbidden_facts", "expected_sources"):
            path = _write(tmp_path, [json.dumps(_q(**{field: ["  "]}))])
            with pytest.raises(ValueError, match="blank"):
                golden.load_set(path)

    def test_a_fact_must_match_whole_numbers_and_words(self):
        q = golden.Question(**_q(expected_facts=["10"], forbidden_facts=["19,000"]))
        s = golden.score_answer(q, "It takes 100 hours and costs $119,000.")
        assert s["facts_missing"] == ["10"] and s["forbidden_facts"] == []
        s = golden.score_answer(q, "It takes 10 hours and costs $19,000.")
        assert s["facts_missing"] == [] and s["forbidden_facts"] == ["19,000"]
        assert golden.score_answer(golden.Question(**_q()), "Price $12,3001.")["facts_missing"] == ["$12,300"]
        assert golden.score_answer(golden.Question(**_q()), "Price $12,300.")["facts_missing"] == []

    def test_only_the_final_sources_list_is_cut_off(self):
        q = golden.Question(**_q(forbidden_facts=["$19,000"]))
        answer = "Intro [Sources] mention\nThe price is $19,000 and $12,300\n\n[Sources]\n  - plan_v2.md\n"
        s = golden.score_answer(q, answer)
        assert s["forbidden_facts"] == ["$19,000"] and s["facts_missing"] == []

    @pytest.mark.parametrize("path", ["./plan_v2.md", "sub/../plan_v2.md", "PLAN_V2.MD"])
    def test_verify_rejects_paths_that_can_never_match_a_result(self, tmp_path, path):
        problems = TestVerifySet()._verify(tmp_path, expected_sources=[path])
        # a case-sensitive filesystem reports the wrong-case name as missing instead; either way it is refused
        assert any(path in p and ("exactly" in p or "not found" in p) for p in problems)

    def test_an_absolute_path_is_rejected(self, tmp_path):
        absolute = str(tmp_path / "plan_v2.md")
        assert any("exactly" in p for p in TestVerifySet()._verify(tmp_path, expected_sources=[absolute]))

    def test_a_source_both_expected_and_forbidden_is_reported(self, tmp_path):
        problems = TestVerifySet()._verify(tmp_path, forbidden_sources=["plan_v2.md"])
        assert any("both expected and forbidden" in p for p in problems)

    def test_search_errors_are_counted(self):
        q = golden.Question(**_q())

        def boom(question, k):
            raise OSError("down")
        report = golden.run([q], mode="search", search=boom)
        assert report["summary"]["search"]["errors"] == 1
        assert "1 errors" in golden.format_report(report)

    def test_a_run_that_scored_nothing_is_not_a_pass(self, tmp_path, capsys):
        q = golden.Question(**_q(category="lookup"))
        report = golden.run([q], mode="review", review=lambda _: "x")
        assert report["summary"] == {} and "nothing was scored" in golden.format_report(report)

    def test_the_exit_code_fails_on_errors_in_any_mode(self):
        q = golden.Question(**_q())

        def boom(_):
            raise OSError("down")
        report = golden.run([q], mode="chat", chat=boom)
        assert golden.exit_code(report, None) == 1
        assert golden.exit_code(golden.run([q], mode="review", review=boom, review_categories=set()), None) == 1

    def test_fail_under_needs_search_mode(self):
        q = golden.Question(**_q())
        report = golden.run([q], mode="chat", chat=lambda _: "$12,300\n\n[Sources]\n  - plan_v2.md\n")
        assert golden.exit_code(report, 0.5) == 2
        assert golden.exit_code(report, None) == 0

    def test_a_redirect_is_not_followed_so_the_token_stays_with_the_given_host(self):
        import http.server
        import threading
        seen = []

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/elsewhere")
                self.end_headers()

            def log_message(self, *a):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with pytest.raises(Exception, match="302|redirect"):
                golden._request(f"http://127.0.0.1:{server.server_port}/x", 5)
        finally:
            server.shutdown()
        assert seen == ["/x"]

    def test_has_never_matches_a_blank_fact_and_respects_boundaries(self):
        assert golden.has("anything", "") is False and golden.has("anything", "  ") is False
        assert golden.has("took 10 hours", "10") and not golden.has("took 100 hours", "10")
        assert golden.has("pay $19,000 now", "$19,000") and not golden.has("pay $145,000 now", "45,000")

    def test_verify_matches_whole_numbers_too(self, tmp_path):
        kb = _kb(tmp_path)
        (kb / "num.md").write_text("It takes 100 hours and costs $145,000.")
        verify = lambda **over: golden.verify_set(  # noqa: E731
            golden.load_set(_write(tmp_path, [json.dumps(_q(**over))])), str(kb))
        assert any("fact '10'" in p for p in verify(expected_sources=["num.md"], expected_facts=["10"]))
        assert any("'45,000'" in p and "proves nothing" in p
                   for p in verify(forbidden_sources=["num.md"], forbidden_facts=["45,000"]))
        assert verify(forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["$12,30"]) != []  # not in the old file
        assert not any("also" in p for p in verify(forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["$12,30"]))

    def test_search_facts_respect_boundaries(self):
        q = golden.Question(**_q(expected_facts=["10"]))
        assert golden.score_search(q, [{"source": "plan_v2.md", "text": "took 100 hours"}], 3)["facts_missing"] == ["10"]
        assert golden.score_search(q, [{"source": "plan_v2.md", "text": "took 10 hours"}], 3)["facts_missing"] == []


class TestEquivalentWording:
    """Facts are matched by meaning of the figure, not by punctuation or by 'a' versus 'per'."""

    @pytest.mark.parametrize("fact, text", [
        ("$225 to $255 a month", "all three cost $225–$255 per month"),
        ("$225 to $255 a month", "about $225-255 a month"),
        ("$4,100 to $4,700", "totals $4,100–$4,700, bought outright"),
        ("8 to 10 weeks", "it takes 8–10 weeks"),
        ("$95 a business day", "about $95 per business day"),
    ])
    def test_the_same_figure_written_another_way_matches(self, fact, text):
        assert golden.has(golden.norm(text), fact)

    @pytest.mark.parametrize("fact, text", [
        ("$225 to $255 a month", "$225 to $275 a month"),
        ("$225 to $255 a month", "$25 to $255 a month"),
        ("$95 a business day", "$95 a month"),
        ("2026-11-09", "2026 to 11 to 09 and 2026-11-10"),
    ])
    def test_a_different_figure_still_does_not_match(self, fact, text):
        assert not golden.has(golden.norm(text), fact)

    def test_dates_and_phone_style_numbers_are_left_alone(self):
        assert golden.norm("2026-11-09") == "2026-11-09"
        assert golden.norm("call 555-123-4567") == "call 555-123-4567"

    def test_alternatives_separated_by_a_bar_match_when_any_is_present(self):
        assert golden.has(golden.norm("The data is assigned to you."), "belong to you | assigned to you")
        assert not golden.has(golden.norm("The data stays with the lessor."), "belong to you | assigned to you")

    def test_a_blank_alternative_is_rejected_when_the_set_is_loaded(self, tmp_path):
        path = _write(tmp_path, [json.dumps(_q(expected_facts=["belong to you | "]))])
        with pytest.raises(ValueError):
            golden.load_set(path)

    def test_an_old_figure_in_any_wording_is_still_caught(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"], forbidden_facts=["10 hours a month"]))
        assert golden.score_answer(q, "It includes 10 hours per month of support.")["forbidden_facts"] == [
            "10 hours a month"]

    def test_verify_accepts_a_fact_when_any_alternative_is_in_the_expected_source(self, tmp_path):
        kb = _kb(tmp_path)
        q = golden.Question(**_q(expected_facts=["costs $99 | costs $12,300"]))
        assert golden.verify_set([q], str(kb)) == []
        q = golden.Question(**_q(expected_facts=["costs $99 | costs $98"]))
        assert any("not found" in p for p in golden.verify_set([q], str(kb)))


class TestRangeReadingIsNarrow:
    def test_a_spaced_hyphen_between_small_numbers_is_not_a_range(self):
        assert golden.norm("Phase 1 - 2 engineers") == "phase 1 - 2 engineers"
        assert not golden.has(golden.norm("Phase 1 - 2 engineers"), "1 to 2 engineers")

    @pytest.mark.parametrize("fact, text", [
        ("£5 to £10", "costs £5-£10"),
        ("€5 to €10 a month", "€5-10 per month"),
    ])
    def test_pound_and_euro_ranges_are_read_like_dollar_ranges(self, fact, text):
        assert golden.has(golden.norm(text), fact)


class TestPerUnitSlashes:
    @pytest.mark.parametrize("text, fact", [
        ("about $225–$255/month in total", "$225 to $255 a month"),
        ("$225-$255/mo", "$225 to $255 a month"),
        ("$95/day of billable work", "$95 a day"),
        ("$62,000/year", "$62,000 a year"),
        ("10 hours/month of support", "10 hours a month"),
        ("billed $40/hr", "$40 a hour"),
    ])
    def test_a_slash_unit_reads_like_a_per_unit(self, text, fact):
        assert golden.has(golden.norm(text), fact)

    @pytest.mark.parametrize("text", ["and/or the month", "TCP/IP monthly", "10 hours/months", "1/2 month", "https://x/month/"])
    def test_other_slashes_are_left_alone(self, text):
        assert "a month" not in golden.norm(text) and "a mo " not in golden.norm(text)


class TestOldFigureLabelledAsOld:
    FACT = "$19,000"

    def _score(self, answer):
        q = golden.Question(**_q(forbidden_facts=[self.FACT]))
        return golden.score_answer(q, answer)

    def test_a_figure_stated_as_current_is_a_leak(self):
        s = self._score("The price is $19,000.")
        assert s["forbidden_facts"] == [self.FACT] and s["forbidden_labelled"] == []

    @pytest.mark.parametrize("answer", [
        "The price is $12,300. The earlier figure of $19,000 is superseded.",
        "It is $12,300 now; it used to be $19,000.",
        "Previously the price was $19,000, before the change.",
        "$12,300 today (replaced the old $19,000 quote).",
    ])
    def test_a_figure_named_as_old_in_the_same_sentence_or_line_is_labelled(self, answer):
        s = self._score(answer)
        assert s["forbidden_facts"] == [] and s["forbidden_labelled"] == [self.FACT]

    def test_a_list_under_an_earlier_figures_heading_is_labelled(self):
        s = self._score("It is $12,300.\n\n### Earlier figures (now superseded)\n\n- v1.6: **$19,000**\n- v1.8: $19,000")
        assert s["forbidden_facts"] == [] and s["forbidden_labelled"] == [self.FACT]

    def test_a_list_after_a_lead_in_line_ending_in_a_colon_is_labelled(self):
        s = self._score("It is $12,300.\n\nThese older quotes no longer apply:\n- $19,000")
        assert s["forbidden_facts"] == [] and s["forbidden_labelled"] == [self.FACT]

    def test_one_unlabelled_mention_among_labelled_ones_is_still_a_leak(self):
        s = self._score("The earlier figure of $19,000 is superseded.\n\nSo the price is $19,000.")
        assert s["forbidden_facts"] == [self.FACT] and s["forbidden_labelled"] == []

    def test_a_version_tag_alone_does_not_make_it_old(self):
        s = self._score("Proposal v1.12 costs $19,000.")
        assert s["forbidden_facts"] == [self.FACT]

    def test_a_marker_in_another_paragraph_does_not_label_it(self):
        s = self._score("Compared with the previous quote, things changed.\n\nThe price is $19,000.")
        assert s["forbidden_facts"] == [self.FACT]

    def test_a_heading_stops_labelling_at_the_next_heading(self):
        s = self._score("### Earlier figures (superseded)\n\n- nothing here\n\n### Current price\n\nIt is $19,000.")
        assert s["forbidden_facts"] == [self.FACT]

    def test_the_marker_must_be_a_word_not_part_of_one(self):
        assert self._score("The threshold price is $19,000.")["forbidden_facts"] == [self.FACT]
        assert self._score("The golden price is $19,000.")["forbidden_facts"] == [self.FACT]

    def test_a_labelled_figure_is_not_a_miss_and_is_counted_separately(self):
        q = golden.Question(**_q(forbidden_sources=["archive/plan_v1.md"], forbidden_facts=[self.FACT]))
        report = golden.run([q], mode="chat", chat=lambda _: (
            "It is $12,300 to $14,700. The earlier $19,000 is superseded.\n\n[Sources]\n  - plan_v2.md"))
        a = report["summary"]["chat"]
        assert a["forbidden_fact_rate"] == 0.0 and a["forbidden_labelled"] == 1
        text = golden.format_report(report)
        assert "old figures stated 0%" in text and "quoted but labelled as old 1" in text
        assert "No misses." in text

    def test_a_failed_call_still_reports_the_new_field(self):
        q = golden.Question(**_q(forbidden_facts=[self.FACT]))

        def boom(_):
            raise TimeoutError("slow")
        assert golden.run([q], mode="chat", chat=boom)["results"][0]["chat"]["forbidden_labelled"] == []


class TestScorerEdgeCases:
    def test_a_semicolon_ends_the_sentence_so_an_old_word_before_it_does_not_label_the_figure(self):
        q = golden.Question(**_q(forbidden_facts=["$19,000"]))
        s = golden.score_answer(q, "The old plan is gone; the price is $19,000.")
        assert s["forbidden_facts"] == ["$19,000"] and s["forbidden_labelled"] == []

    def test_a_fact_spread_over_two_lines_still_counts_as_stated(self):
        q = golden.Question(**_q(forbidden_facts=["10 hours a month"]))
        s = golden.score_answer(q, "Support includes 10 hours\na month of help.")
        assert s["forbidden_facts"] == ["10 hours a month"]

    def test_a_fact_that_contains_a_full_stop_is_judged_on_its_whole_line(self):
        q = golden.Question(**_q(forbidden_facts=["Phase 1. Cost $19,000"]))
        assert golden.score_answer(q, "Earlier: Phase 1. Cost $19,000 applied.")["forbidden_labelled"] == [
            "Phase 1. Cost $19,000"]
        assert golden.score_answer(q, "Now: Phase 1. Cost $19,000 applies.")["forbidden_facts"] == [
            "Phase 1. Cost $19,000"]

    def test_every_short_unit_is_spelled_out(self):
        assert golden.has(golden.norm("$20/wk"), "$20 a week")
        assert golden.has(golden.norm("$20/yr"), "$20 a year")
        assert golden.has(golden.norm("$20/hr"), "$20 a hour")
