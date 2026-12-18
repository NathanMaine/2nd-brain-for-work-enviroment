"""Tests for the llama.cpp model clients: LLM, embeddings, reranker.

HTTP is served by ``httpx.MockTransport`` so request payloads (thinking
switch, query instruction, rerank body) are asserted exactly.
"""
import json

import httpx
import pytest

import forge.config as config
from forge.core import embeddings, llm_client, reranker


@pytest.fixture
def mock_http(monkeypatch):
    """Route every httpx.AsyncClient through a handler; returns captured requests."""
    captured: list[httpx.Request] = []
    state = {"handler": None}
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        def _handle(request: httpx.Request):
            captured.append(request)
            return state["handler"](request)
        kwargs.pop("transport", None)
        return real_client(*args, transport=httpx.MockTransport(_handle), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)

    def set_handler(fn):
        state["handler"] = fn
    set_handler.captured = captured
    return set_handler


def _chat(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

class TestLLMClient:
    @pytest.mark.asyncio
    async def test_payload_disables_thinking_and_uses_model(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json=_chat("hi")))
        result = await llm_client.chat_completion([{"role": "user", "content": "x"}])
        body = json.loads(mock_http.captured[0].content)
        assert str(mock_http.captured[0].url) == f"{config.LLM_URL}/v1/chat/completions"
        assert body["model"] == config.LLM_MODEL
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert result["choices"][0]["message"]["content"] == "hi"

    @pytest.mark.asyncio
    async def test_thinking_block_stripped(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json=_chat("<think>plan...</think>\nAnswer")))
        result = await llm_client.chat_completion([{"role": "user", "content": "x"}])
        assert result["choices"][0]["message"]["content"] == "Answer"

    def test_unterminated_thinking_yields_empty(self):
        assert llm_client.strip_thinking("<think>still going") == ""

    @pytest.mark.asyncio
    async def test_http_error_returns_none(self, mock_http):
        mock_http(lambda r: httpx.Response(500, text="boom"))
        assert await llm_client.chat_completion([{"role": "user", "content": "x"}]) is None

    @pytest.mark.asyncio
    async def test_connect_error_returns_none(self, mock_http):
        def fail(r):
            raise httpx.ConnectError("refused", request=r)
        mock_http(fail)
        assert await llm_client.chat_completion([{"role": "user", "content": "x"}]) is None

    @pytest.mark.asyncio
    async def test_classify_json_requests_json_mode(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json=_chat('{"verdict": "supported"}')))
        result = await llm_client.classify_json("judge this")
        body = json.loads(mock_http.captured[0].content)
        assert body["response_format"] == {"type": "json_object"}
        assert body["temperature"] == 0.1
        assert result == {"verdict": "supported"}

    @pytest.mark.asyncio
    async def test_classify_json_retries_then_parses(self, mock_http):
        replies = iter([_chat("not json"), _chat('Sure: {"ok": true} done')])
        mock_http(lambda r: httpx.Response(200, json=next(replies)))
        assert await llm_client.classify_json("x") == {"ok": True}
        assert len(mock_http.captured) == 2

    @pytest.mark.asyncio
    async def test_classify_json_gives_up(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json=_chat("never json")))
        assert await llm_client.classify_json("x", max_retries=2) is None

    def test_extract_json_variants(self):
        assert llm_client._extract_json('```json\n{"a": 1}\n```') == {"a": 1}
        assert llm_client._extract_json('<think>x</think>{"a": 2}') == {"a": 2}
        assert llm_client._extract_json("[1, 2]") is None

    @pytest.mark.asyncio
    async def test_stream_yields_chunks(self, mock_http):
        sse = 'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n'
        mock_http(lambda r: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
        chunks = [c async for c in llm_client.stream_completion([{"role": "user", "content": "x"}])]
        assert chunks == [{"choices": [{"delta": {"content": "a"}}]}]

    @pytest.mark.asyncio
    async def test_ping(self, mock_http):
        mock_http(lambda r: httpx.Response(200 if r.url.path == "/health" else 404))
        assert await llm_client.ping("http://llm:8080") is True

    @pytest.mark.asyncio
    async def test_ping_down(self, mock_http):
        def fail(r):
            raise httpx.ConnectError("refused", request=r)
        mock_http(fail)
        assert await llm_client.ping("http://llm:8080") is False


# ---------------------------------------------------------------------------
# Embeddings (llama-server /v1/embeddings)
# ---------------------------------------------------------------------------

class TestEmbeddingBackend:
    @pytest.fixture(autouse=True)
    def _clear(self):
        embeddings.clear_cache()
        yield
        embeddings.clear_cache()

    def test_query_format_matches_qwen3_embedding(self, monkeypatch):
        monkeypatch.setattr(config, "EMBED_QUERY_INSTRUCTION", "Find it")
        assert embeddings.format_query("where?") == "Instruct: Find it\nQuery:where?"

    @pytest.mark.asyncio
    async def test_query_gets_instruction_documents_do_not(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json={"data": [
            {"index": i, "embedding": [float(i)]} for i in range(len(json.loads(r.content)["input"]))
        ]}))
        await embeddings.get_embedding("widget plan")
        await embeddings.get_embeddings_batch(["doc text"])
        q_body = json.loads(mock_http.captured[0].content)
        d_body = json.loads(mock_http.captured[1].content)
        assert q_body["input"][0].startswith("Instruct: ")
        assert q_body["input"][0].endswith("Query:widget plan")
        assert d_body["input"] == ["doc text"]
        assert d_body["model"] == config.EMBED_MODEL

    @pytest.mark.asyncio
    async def test_batches_and_orders_by_index(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 2)

        def handler(r):
            n = len(json.loads(r.content)["input"])
            # return out of order to check sorting by index
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [float(i)]} for i in reversed(range(n))
            ]})
        mock_http(handler)
        vecs = await embeddings.infer_embedding(["a", "b", "c"])
        assert vecs == [[0.0], [1.0], [0.0]]
        assert len(mock_http.captured) == 2

    @pytest.mark.asyncio
    async def test_count_mismatch_fails(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json={"data": []}))
        assert await embeddings.infer_embedding(["a"]) is None

    @pytest.mark.asyncio
    async def test_server_down_returns_none(self, mock_http):
        def fail(r):
            raise httpx.ConnectError("refused", request=r)
        mock_http(fail)
        assert await embeddings.get_embedding("x") is None


# ---------------------------------------------------------------------------
# Reranker (llama-server --rerank)
# ---------------------------------------------------------------------------

class TestReranker:
    @pytest.fixture(autouse=True)
    def _enable(self, monkeypatch):
        monkeypatch.setattr(config, "RERANK_ENABLED", True)

    @pytest.mark.asyncio
    async def test_scores_in_input_order(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json={"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1},
        ]}))
        scores = await reranker.rerank_scores("q", ["a", "b"])
        body = json.loads(mock_http.captured[0].content)
        assert body == {"model": config.RERANK_MODEL, "query": "q", "documents": ["a", "b"]}
        assert str(mock_http.captured[0].url).endswith("/v1/rerank")
        assert scores == [0.1, 0.9]

    @pytest.mark.asyncio
    async def test_rerank_sorts_and_truncates(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json={"results": [
            {"index": 0, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.8},
            {"index": 2, "relevance_score": 0.5},
        ]}))
        items = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        ranked = await reranker.rerank("q", items, top_k=2)
        assert [i["text"] for i in ranked] == ["b", "c"]
        assert ranked[0]["rerank_score"] == 0.8

    @pytest.mark.asyncio
    async def test_missing_scores_fall_back(self, mock_http):
        mock_http(lambda r: httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1.0}]}))
        items = [{"text": "a"}, {"text": "b"}]
        assert await reranker.rerank("q", items) == items

    @pytest.mark.asyncio
    async def test_server_error_falls_back(self, mock_http):
        mock_http(lambda r: httpx.Response(503))
        items = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        assert await reranker.rerank("q", items, top_k=2) == items[:2]

    @pytest.mark.asyncio
    async def test_disabled_makes_no_request(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "RERANK_ENABLED", False)
        mock_http(lambda r: httpx.Response(500))
        assert await reranker.rerank_scores("q", ["a"]) is None
        assert mock_http.captured == []
