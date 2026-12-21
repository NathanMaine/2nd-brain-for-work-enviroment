"""Shared test configuration.

Model servers (LLM, embeddings, reranker) are never contacted from tests:
the reranker is disabled by default so retrieval falls back to fused
vector/BM25 order.  Tests that exercise the reranker enable it explicitly
and mock the HTTP call.
"""
import pytest

import forge.config as config


@pytest.fixture(autouse=True)
def _no_live_reranker(monkeypatch):
    monkeypatch.setattr(config, "RERANK_ENABLED", False)
    monkeypatch.setattr(config, "RERANK_BACKEND", "cross-encoder")  # the judge calls the chat model


@pytest.fixture(autouse=True)
def _fresh_version_registry():
    """Each test starts with no cached view of which documents are superseded."""
    from forge.core import versions
    versions.reset()
    yield
    versions.reset()


@pytest.fixture(autouse=True)
def _allow_testclient_host(monkeypatch):
    """Starlette's TestClient sends ``Host: testserver``."""
    monkeypatch.setattr(config, "ALLOWED_HOSTS", config.ALLOWED_HOSTS | {"testserver"})


@pytest.fixture(autouse=True)
def _fast_startup(monkeypatch):
    """App startup tries Qdrant once in tests (production retries for ~30 s)."""
    monkeypatch.setenv("QDRANT_STARTUP_ATTEMPTS", "1")


@pytest.fixture
def redaction_on(monkeypatch):
    """Redaction is off by default; tests of the redaction itself switch it on."""
    monkeypatch.setattr(config, "PII_REDACTION", True)
