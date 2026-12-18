"""Tests for the hosted-API (``AI_BACKEND=remote``) support.

Covers: configuration switches, authentication headers on every model call,
llama.cpp-only request fields being omitted for hosted endpoints, and the
health probe path.
"""
import importlib
import json

import httpx
import pytest

import forge.config as config
from forge.core import embeddings, llm_client, reranker
from forge.core.utils import ai_headers


@pytest.fixture
def reload_config(monkeypatch):
    """Reload forge.config with env overrides; restore pristine defaults afterwards."""
    def _reload(**env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(config)
    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


@pytest.fixture
def mock_http(monkeypatch):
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
# Configuration
# ---------------------------------------------------------------------------

class TestBackendConfig:
    def test_default_backend_is_local(self, reload_config):
        cfg = reload_config()
        assert cfg.AI_BACKEND == "local"
        assert cfg.AI_HEALTH_PATH == "/health"
        assert cfg.LLM_SEND_TEMPLATE_KWARGS is True
        assert cfg.EMBED_QUERY_INSTRUCTION  # Qwen instruction kept for local models

    def test_remote_backend_defaults(self, reload_config):
        cfg = reload_config(AI_BACKEND="remote")
        assert cfg.AI_BACKEND == "remote"
        assert cfg.AI_HEALTH_PATH == "/v1/models"
        assert cfg.LLM_SEND_TEMPLATE_KWARGS is False
        assert cfg.EMBED_QUERY_INSTRUCTION == ""

    def test_backend_is_case_and_space_insensitive(self, reload_config):
        assert reload_config(AI_BACKEND=" Remote ").AI_BACKEND == "remote"

    def test_invalid_backend_rejected(self, reload_config):
        with pytest.raises(ValueError, match="AI_BACKEND"):
            reload_config(AI_BACKEND="cloud")

    def test_remote_defaults_can_be_overridden(self, reload_config):
        cfg = reload_config(AI_BACKEND="remote", AI_HEALTH_PATH="/healthz",
                            LLM_SEND_TEMPLATE_KWARGS="true",
                            EMBED_QUERY_INSTRUCTION="search_query:")
        assert cfg.AI_HEALTH_PATH == "/healthz"
        assert cfg.LLM_SEND_TEMPLATE_KWARGS is True
        assert cfg.EMBED_QUERY_INSTRUCTION == "search_query:"

    def test_api_key_defaults(self, reload_config):
        cfg = reload_config()
        assert cfg.AI_API_KEY == ""
        assert cfg.AI_AUTH_HEADER == "Authorization"


# ---------------------------------------------------------------------------
# ai_headers
# ---------------------------------------------------------------------------

class TestAiHeaders:
    def test_no_key_no_headers(self, monkeypatch):
        monkeypatch.setattr(config, "AI_API_KEY", "")
        assert ai_headers() == {}

    def test_bearer_by_default(self, monkeypatch):
        monkeypatch.setattr(config, "AI_API_KEY", "k-123")
        monkeypatch.setattr(config, "AI_AUTH_HEADER", "Authorization")
        assert ai_headers() == {"Authorization": "Bearer k-123"}

    def test_custom_header_sends_raw_key(self, monkeypatch):
        monkeypatch.setattr(config, "AI_API_KEY", "k-123")
        monkeypatch.setattr(config, "AI_AUTH_HEADER", "api-key")
        assert ai_headers() == {"api-key": "k-123"}

    def test_key_is_stripped(self, monkeypatch):
        monkeypatch.setattr(config, "AI_API_KEY", "  k-123\n")
        monkeypatch.setattr(config, "AI_AUTH_HEADER", "Authorization")
        assert ai_headers() == {"Authorization": "Bearer k-123"}


# ---------------------------------------------------------------------------
# Requests carry the key
# ---------------------------------------------------------------------------

@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setattr(config, "AI_API_KEY", "k-123")
    monkeypatch.setattr(config, "AI_AUTH_HEADER", "Authorization")


class TestAuthOnRequests:
    @pytest.mark.asyncio
    async def test_chat_sends_key(self, mock_http, keyed):
        mock_http(lambda r: httpx.Response(200, json=_chat("hi")))
        await llm_client.chat_completion([{"role": "user", "content": "x"}])
        assert mock_http.captured[0].headers["authorization"] == "Bearer k-123"

    @pytest.mark.asyncio
    async def test_stream_sends_key(self, mock_http, keyed):
        mock_http(lambda r: httpx.Response(200, text="data: [DONE]\n\n"))
        _ = [c async for c in llm_client.stream_completion([{"role": "user", "content": "x"}])]
        assert mock_http.captured[0].headers["authorization"] == "Bearer k-123"

    @pytest.mark.asyncio
    async def test_embeddings_send_key(self, mock_http, keyed):
        mock_http(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]}))
        await embeddings.infer_embedding(["x"])
        assert mock_http.captured[0].headers["authorization"] == "Bearer k-123"

    @pytest.mark.asyncio
    async def test_rerank_sends_key(self, mock_http, keyed, monkeypatch):
        monkeypatch.setattr(config, "RERANK_ENABLED", True)
        mock_http(lambda r: httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]}))
        await reranker.rerank_scores("q", ["doc"])
        assert mock_http.captured[0].headers["authorization"] == "Bearer k-123"

    @pytest.mark.asyncio
    async def test_no_key_no_auth_header(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "AI_API_KEY", "")
        mock_http(lambda r: httpx.Response(200, json=_chat("hi")))
        await llm_client.chat_completion([{"role": "user", "content": "x"}])
        assert "authorization" not in mock_http.captured[0].headers


# ---------------------------------------------------------------------------
# llama.cpp-only request field
# ---------------------------------------------------------------------------

class TestTemplateKwargs:
    @pytest.mark.asyncio
    async def test_sent_when_enabled(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "LLM_SEND_TEMPLATE_KWARGS", True)
        mock_http(lambda r: httpx.Response(200, json=_chat("hi")))
        await llm_client.chat_completion([{"role": "user", "content": "x"}])
        body = json.loads(mock_http.captured[0].content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}

    @pytest.mark.asyncio
    async def test_omitted_when_disabled(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "LLM_SEND_TEMPLATE_KWARGS", False)
        mock_http(lambda r: httpx.Response(200, json=_chat("hi")))
        await llm_client.chat_completion([{"role": "user", "content": "x"}])
        body = json.loads(mock_http.captured[0].content)
        assert "chat_template_kwargs" not in body
        assert body["model"] == config.LLM_MODEL


# ---------------------------------------------------------------------------
# Health probe
# ---------------------------------------------------------------------------

class TestPing:
    @pytest.mark.asyncio
    async def test_uses_configured_path(self, mock_http, monkeypatch):
        monkeypatch.setattr(config, "AI_HEALTH_PATH", "/v1/models")
        mock_http(lambda r: httpx.Response(200 if r.url.path == "/v1/models" else 404))
        assert await llm_client.ping("https://ai.example.com") is True
        assert str(mock_http.captured[0].url) == "https://ai.example.com/v1/models"

    @pytest.mark.asyncio
    async def test_sends_key(self, mock_http, keyed):
        mock_http(lambda r: httpx.Response(200))
        await llm_client.ping("https://ai.example.com")
        assert mock_http.captured[0].headers["authorization"] == "Bearer k-123"

    @pytest.mark.asyncio
    async def test_rejected_key_is_unhealthy(self, mock_http, keyed):
        mock_http(lambda r: httpx.Response(401))
        assert await llm_client.ping("https://ai.example.com") is False
