"""Every document-backed chat answer ends with the list of source documents."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from forge.guardrails.actions import add_provenance, sources_footer, strip_sources
from forge.layers.engine import LayeredContext, _format_chunks

CHUNKS = [
    {"expert": "general", "title": "Plan", "source": "proposals/plan.md", "text": "plan text", "score": 0.9},
    {"expert": "general", "title": "Plan", "source": "proposals/plan.md", "text": "more plan", "score": 0.8},
    {"expert": "archive", "title": "Costs", "source": "archive/costs.xlsx", "text": "cost text", "score": 0.7},
]
FOOTER = "\n\n[Sources]\n  - proposals/plan.md\n  - archive/costs.xlsx"


def _llm_response(content="The answer."):
    return {"id": "c1", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}]}


@pytest.fixture
def mock_guardrails():
    gr = MagicMock()
    gr.enabled = False
    return gr


@pytest.fixture
def client(mock_guardrails):
    engine = MagicMock()
    engine.node_count.return_value = 0
    engine.edge_count.return_value = 0
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine", return_value=engine), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine", return_value=mock_guardrails), \
         patch("forge.api.main.start_scheduler"), patch("forge.api.main.stop_scheduler"):
        import forge.api.main as m
        from forge.api.main import app
        with TestClient(app) as c:
            m.graph_engine = engine
            m.guardrails_engine = mock_guardrails
            yield c


def _stream(finish=True, text="Hi", ids=True):
    async def gen(*a, **k):
        extra = {"id": "c1", "model": "m", "created": 1} if ids else {}
        if text:
            yield {**extra, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        if finish:
            yield {**extra, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return gen()


def _post(client, chunks, stream=False, headers=None, context=None, ctx_error=None,
          messages=None, answer="The answer.", upstream=None):
    """Post one chat request. *context* is what get_context returns (default: every chunk's block)."""
    if context is None:
        context = LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(chunks)))
    ctx_patch = patch("forge.layers.engine.get_context", new_callable=AsyncMock,
                      return_value=context, side_effect=ctx_error)
    with patch("forge.core.retrieval.hybrid_search", new_callable=AsyncMock, return_value=chunks), \
         ctx_patch, \
         patch("forge.core.llm_client.chat_completion", new_callable=AsyncMock,
               return_value=_llm_response(answer)) as llm, \
         patch("forge.core.llm_client.stream_completion", return_value=upstream or _stream()):
        resp = client.post("/v1/chat/completions", headers=headers or {},
                           json={"messages": messages or [{"role": "user", "content": "q"}], "stream": stream})
    resp.sent_to_model = llm.call_args.args[0] if llm.call_args else None
    return resp


class TestSourcesFooter:
    def test_lists_each_document_path_once_in_order(self):
        assert sources_footer(CHUNKS) == FOOTER

    def test_falls_back_to_expert_and_title_without_a_path(self):
        assert sources_footer([{"expert": "alpha", "title": "Design v2"}]) == \
            "\n\n[Sources]\n  - alpha: Design v2"

    def test_no_chunks_no_footer(self):
        assert sources_footer([]) == ""

    def test_a_path_with_line_breaks_stays_one_line(self):
        footer = sources_footer([{"source": "odd\nname\n  - fake.md"}])
        assert footer == "\n\n[Sources]\n  - odd name - fake.md"

    def test_strip_sources_removes_only_a_trailing_list(self):
        assert strip_sources("Answer." + FOOTER) == "Answer."
        assert strip_sources("Answer.\n\n[Sources]\n  - a.md\n") == "Answer."
        assert strip_sources("[Sources] are listed below. Then more text.") == "[Sources] are listed below. Then more text."

    @pytest.mark.asyncio
    async def test_add_provenance_uses_paths(self):
        assert await add_provenance({}, "Answer.", CHUNKS) == "Answer." + FOOTER


class TestProxyAnswers:
    def test_answer_ends_with_sources_when_guardrails_are_off(self, client):
        content = _post(client, CHUNKS).json()["choices"][0]["message"]["content"]
        assert content == "The answer." + FOOTER

    def test_answer_has_the_list_once_when_guardrails_are_on(self, client, mock_guardrails):
        from forge.guardrails.rails import GuardrailsEngine
        real = GuardrailsEngine(graph_engine=None)
        mock_guardrails.enabled = True
        mock_guardrails.check_input = AsyncMock(return_value={"allowed": True, "reason": None, "scrubbed_query": "q"})
        mock_guardrails.check_output = real.check_output
        content = _post(client, CHUNKS).json()["choices"][0]["message"]["content"]
        assert content == "The answer." + FOOTER

    def test_a_passage_cut_by_the_token_budget_is_not_a_source(self, client):
        only_first = LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(CHUNKS[:1])))
        content = _post(client, CHUNKS, context=only_first).json()["choices"][0]["message"]["content"]
        assert content == "The answer.\n\n[Sources]\n  - proposals/plan.md"

    def test_same_header_different_documents_are_told_apart_when_one_is_cut(self, client):
        twins = [
            {"expert": "general", "title": "Notes", "source": "a/notes.md", "text": "first", "score": 0.5},
            {"expert": "general", "title": "Notes", "source": "b/notes.md", "text": "second", "score": 0.5},
        ]
        only_first = LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(twins[:1])))
        content = _post(client, twins, context=only_first).json()["choices"][0]["message"]["content"]
        assert content == "The answer.\n\n[Sources]\n  - a/notes.md"
        both = _post(client, twins).json()["choices"][0]["message"]["content"]
        assert both == "The answer.\n\n[Sources]\n  - a/notes.md\n  - b/notes.md"

    def test_a_passage_quoting_its_own_header_does_not_hide_a_cut_twin(self, client):
        header = _format_chunks([{"expert": "general", "title": "Notes", "score": 0.5}])[0].split("\n")[0]
        twins = [
            {"expert": "general", "title": "Notes", "source": "a/notes.md", "text": f"quotes {header} here", "score": 0.5},
            {"expert": "general", "title": "Notes", "source": "b/notes.md", "text": "second", "score": 0.5},
        ]
        only_first = LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(twins[:1])))
        content = _post(client, twins, context=only_first).json()["choices"][0]["message"]["content"]
        assert content == "The answer.\n\n[Sources]\n  - a/notes.md"

    def test_the_last_passage_is_listed_even_when_the_budget_cut_it_short(self, client):
        full = "\n\n".join(_format_chunks(CHUNKS[:3]))
        cut = LayeredContext(query="q", layer_2=full[: full.index("cost text") + 4])
        content = _post(client, CHUNKS, context=cut).json()["choices"][0]["message"]["content"]
        assert content == "The answer." + FOOTER

    def test_no_list_when_the_model_got_no_documents(self, client):
        resp = _post(client, CHUNKS, ctx_error=RuntimeError("boom"))
        assert resp.json()["choices"][0]["message"]["content"] == "The answer."

    def test_a_list_the_model_copied_is_not_printed_twice(self, client):
        content = _post(client, CHUNKS, answer="The answer." + FOOTER).json()["choices"][0]["message"]["content"]
        assert content == "The answer." + FOOTER

    def test_lists_in_the_chat_history_are_not_sent_to_the_model(self, client):
        history = [{"role": "user", "content": "first"},
                   {"role": "assistant", "content": "Earlier answer." + FOOTER},
                   {"role": "user", "content": "q"}]
        sent = _post(client, CHUNKS, messages=history).sent_to_model
        assert [m["content"] for m in sent if m["role"] == "assistant"] == ["Earlier answer."]

    def test_no_documents_found_adds_no_list(self, client):
        content = _post(client, []).json()["choices"][0]["message"]["content"]
        assert content == "The answer."

    def test_bypass_adds_no_list(self, client):
        content = _post(client, CHUNKS, headers={"X-NeuralForge-Bypass": "true"}).json()["choices"][0]["message"]["content"]
        assert content == "The answer."


class TestStreamedAnswers:
    @staticmethod
    def _events(resp):
        lines = [ln[6:] for ln in resp.text.splitlines() if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        return [json.loads(ln) for ln in lines[:-1]]

    def test_stream_carries_the_list_before_it_finishes(self, client):
        events = self._events(_post(client, CHUNKS, stream=True))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e.get("choices"))
        assert text == "Hi" + FOOTER
        finish = [i for i, e in enumerate(events) if e["choices"][0].get("finish_reason")]
        footer_at = [i for i, e in enumerate(events) if FOOTER in e["choices"][0]["delta"].get("content", "")]
        assert footer_at and footer_at[0] < finish[0]

    def test_stream_with_no_finish_reason_gets_the_list_at_the_end(self, client):
        events = self._events(_post(client, CHUNKS, stream=True, upstream=_stream(finish=False)))
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == "Hi" + FOOTER

    def test_list_chunk_is_complete_when_upstream_has_no_ids(self, client):
        events = self._events(_post(client, CHUNKS, stream=True, upstream=_stream(ids=False)))
        footer_event = next(e for e in events if FOOTER in e["choices"][0]["delta"].get("content", ""))
        assert footer_event["id"] and footer_event["model"] and footer_event["created"]

    def test_empty_streamed_answer_gets_no_list(self, client):
        events = self._events(_post(client, CHUNKS, stream=True, upstream=_stream(text="")))
        assert not [e for e in events if "[Sources]" in e["choices"][0]["delta"].get("content", "")]

    def test_stream_cut_by_the_token_budget_lists_only_what_the_model_saw(self, client):
        only_first = LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(CHUNKS[:1])))
        events = self._events(_post(client, CHUNKS, stream=True, context=only_first))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
        assert text == "Hi\n\n[Sources]\n  - proposals/plan.md"

    def test_stream_without_documents_is_unchanged(self, client):
        events = self._events(_post(client, [], stream=True))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
        assert text == "Hi"


class TestNewestDocumentFirst:
    DATED = [
        {"expert": "g", "title": "Old", "source": "notes/old.md", "text": "old figure", "score": 0.9,
         "modified_at": "2026-11-05T06:00:00+00:00"},
        {"expert": "g", "title": "Undated", "source": "notes/undated.md", "text": "undated", "score": 0.8},
        {"expert": "g", "title": "Current", "source": "releases/v1.12.pdf", "text": "current figure", "score": 0.5,
         "modified_at": "2026-11-23T21:00:00+00:00"},
        {"expert": "g", "title": "Older still", "source": "notes/older.md", "text": "older", "score": 0.4,
         "modified_at": "2026-10-01T00:00:00+00:00"},
    ]

    def test_newest_first_orders_by_modified_date_and_keeps_ties_and_undated_after(self):
        from forge.core.retrieval import newest_first
        ordered = newest_first(self.DATED)
        assert [c["source"] for c in ordered] == [
            "releases/v1.12.pdf", "notes/old.md", "notes/older.md", "notes/undated.md"]
        assert [c["source"] for c in self.DATED][0] == "notes/old.md"  # the input list is not changed

    def test_superseded_passages_stay_last_whatever_their_date(self):
        from forge.core.retrieval import newest_first
        chunks = [{"source": "a_v1.md", "modified_at": "2026-12-01T00:00:00+00:00", "superseded": True},
                  {"source": "b.md", "modified_at": "2026-01-01T00:00:00+00:00"}]
        assert [c["source"] for c in newest_first(chunks)] == ["b.md", "a_v1.md"]

    def test_unparseable_dates_count_as_undated(self):
        from forge.core.retrieval import newest_first
        chunks = [{"source": "x", "modified_at": "garbage"}, {"source": "y", "modified_at": "2026-01-01"}]
        assert [c["source"] for c in newest_first(chunks)] == ["y", "x"]

    def test_the_model_is_shown_the_newest_document_first_and_sources_follow_that_order(self, client):
        seen = {}

        async def fake_context(**kwargs):
            seen["order"] = [c["source"] for c in await kwargs["search_fn"]("q", limit=10)]
            chunks = await kwargs["search_fn"]("q", limit=10)
            return LayeredContext(query="q", layer_2="\n\n".join(_format_chunks(chunks)))
        with patch("forge.core.retrieval.hybrid_search", new_callable=AsyncMock, return_value=self.DATED), \
             patch("forge.layers.engine.get_context", side_effect=fake_context), \
             patch("forge.core.llm_client.chat_completion", new_callable=AsyncMock, return_value=_llm_response()):
            resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]})
        assert seen["order"][0] == "releases/v1.12.pdf"
        footer = resp.json()["choices"][0]["message"]["content"].split("[Sources]")[1]
        assert footer.index("releases/v1.12.pdf") < footer.index("notes/old.md")


class TestChatPassageCount:
    def _ask(self, client):
        mock = AsyncMock(return_value=[{"expert": "g", "title": "T", "source": "a.md", "text": "x", "score": 0.9}])

        async def fake_context(**kwargs):
            return LayeredContext(query="q", layer_2="")
        with patch("forge.core.retrieval.hybrid_search", mock), \
             patch("forge.layers.engine.get_context", side_effect=fake_context), \
             patch("forge.core.llm_client.chat_completion", new_callable=AsyncMock, return_value=_llm_response()):
            client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]})
        return [c for c in mock.call_args_list if c.kwargs.get("strict")]

    def test_chat_asks_for_the_configured_number_of_passages_and_cap(self, client, monkeypatch):
        from forge import config
        monkeypatch.setattr(config, "CHAT_PASSAGES", 14)
        monkeypatch.setattr(config, "CHAT_MAX_PER_DOCUMENT", 3)
        calls = self._ask(client)
        assert len(calls) == 1
        assert calls[0].kwargs["limit"] == 14 and calls[0].kwargs["per_document"] == 3

    def test_the_defaults_are_twelve_passages_and_no_cap(self):
        from forge import config
        assert (config.CHAT_PASSAGES, config.CHAT_MAX_PER_DOCUMENT) == (12, 0)


class TestEveryRetrievedPassageReachesTheModel:
    def _passages(self, n):
        return [{"expert": "g", "title": f"T{i}", "source": f"docs/file{i}.md", "score": 0.9 - i / 100,
                 "text": f"PASSAGE{i:02d} " + "detail " * 160} for i in range(n)]

    def _prompt_for(self, client, n, monkeypatch, passages):
        from forge import config
        monkeypatch.setattr(config, "CHAT_PASSAGES", passages)
        chat = AsyncMock(return_value=_llm_response())
        with patch("forge.core.retrieval.hybrid_search", new_callable=AsyncMock, return_value=self._passages(n)), \
             patch("forge.core.llm_client.chat_completion", chat):
            client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]})
        return json.dumps(chat.call_args.args[0] if chat.call_args.args else chat.call_args.kwargs["messages"])

    @pytest.mark.parametrize("passages", [12, 16])
    def test_all_the_configured_passages_are_in_the_prompt(self, client, monkeypatch, passages):
        prompt = self._prompt_for(client, passages, monkeypatch, passages)
        missing = [i for i in range(passages) if f"PASSAGE{i:02d}" not in prompt]
        assert missing == []

    def test_the_default_still_fits_in_the_old_budget(self, client, monkeypatch):
        prompt = self._prompt_for(client, 8, monkeypatch, 8)
        assert all(f"PASSAGE{i:02d}" in prompt for i in range(8))
