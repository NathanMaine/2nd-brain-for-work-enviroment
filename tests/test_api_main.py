"""Tests for forge.api.main -- FastAPI app, health, lifespan, index."""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from fastapi.testclient import TestClient


# --- Fixtures ---

@pytest.fixture
def _patch_lifespan():
    """Patch lifespan dependencies so the app starts without real services."""
    with patch("forge.api.main.GraphStore") as mock_store_cls, \
         patch("forge.api.main.GraphEngine") as mock_engine_cls, \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine") as mock_gr_cls, \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):

        mock_store = MagicMock()
        mock_store.save = MagicMock()
        mock_store_cls.return_value = mock_store

        mock_engine = MagicMock()
        mock_engine.node_count.return_value = 5
        mock_engine.edge_count.return_value = 3
        mock_engine.load = MagicMock()
        mock_engine.store = mock_store
        mock_engine_cls.return_value = mock_engine

        mock_gr = MagicMock()
        mock_gr.enabled = False
        mock_gr_cls.return_value = mock_gr

        yield {"store": mock_store, "engine": mock_engine, "guardrails": mock_gr}


@pytest.fixture
def client(_patch_lifespan):
    """Create a TestClient with patched lifespan."""
    from forge.api.main import app
    with TestClient(app) as c:
        yield c


# --- Tests ---

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="green"):
            resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_version(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="green"):
            data = client.get("/health").json()
        assert data["version"] == "1.1.0-apple-silicon"

    def test_health_has_status(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="green"), \
             patch("forge.core.llm_client.ping", new_callable=AsyncMock, return_value=True):
            data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["problems"] == []

    def test_health_degraded_when_model_server_down(self, client):
        """Upstream always said healthy; now a down dependency is reported."""
        async def ping(url=None):
            return ":8082" not in (url or "")

        import forge.config as config
        with patch("forge.core.qdrant_client.get_status", return_value="green"), \
             patch("forge.core.llm_client.ping", side_effect=ping), \
             patch.object(config, "RERANK_ENABLED", True), \
             patch.object(config, "RERANK_URL", "http://host:8082"):
            data = client.get("/health").json()
        assert data["status"] == "degraded"
        assert data["problems"] == ["reranker"]
        assert data["services"]["models"]["llm"] is True

    def test_health_degraded_when_qdrant_down(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="red"), \
             patch("forge.core.llm_client.ping", new_callable=AsyncMock, return_value=True):
            data = client.get("/health").json()
        assert data["status"] == "degraded"
        assert "qdrant" in data["problems"]


class TestApiToken:
    def test_no_token_configured_allows_requests(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="green"):
            assert client.get("/api/ingest/folder/status").status_code == 200

    def test_token_required_when_configured(self, client):
        import forge.config as config
        with patch.object(config, "FORGE_API_TOKEN", "s3cret"):
            assert client.get("/api/ingest/folder/status").status_code == 401
            ok = client.get("/api/ingest/folder/status", headers={"Authorization": "Bearer s3cret"})
            assert ok.status_code == 200
            # /health stays open for local monitoring
            with patch("forge.core.qdrant_client.get_status", return_value="green"):
                assert client.get("/health").status_code == 200

    def test_health_has_services(self, client):
        with patch("forge.core.qdrant_client.get_status", return_value="green"):
            data = client.get("/health").json()
        assert "services" in data
        assert "qdrant" in data["services"]
        assert "graph" in data["services"]
        assert "guardrails" in data["services"]
        assert "scheduler" in data["services"]

    def test_health_qdrant_down(self, client):
        with patch("forge.core.qdrant_client.get_status", side_effect=Exception("down")):
            data = client.get("/health").json()
        assert data["services"]["qdrant"] == "red"


class TestIndexRoute:
    def test_index_returns_response(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_index_without_web_dir(self, client):
        with patch("os.path.isfile", return_value=False):
            resp = client.get("/")
        # Should still return 200 (either HTML or JSON fallback)
        assert resp.status_code == 200


class TestLifespan:
    def test_app_creates_engine(self, _patch_lifespan):
        from forge.api.main import app
        with TestClient(app):
            from forge.api.main import get_graph_engine
            engine = get_graph_engine()
            assert engine is not None

    def test_app_creates_guardrails(self, _patch_lifespan):
        from forge.api.main import app
        with TestClient(app):
            from forge.api.main import get_guardrails_engine
            gr = get_guardrails_engine()
            assert gr is not None

    def test_app_title(self, _patch_lifespan):
        from forge.api.main import app
        assert app.title == "NeuralForge"

    def test_app_version(self, _patch_lifespan):
        from forge.api.main import app
        assert app.version == "1.0.0"

    def test_get_graph_store_returns_store(self, _patch_lifespan):
        from forge.api.main import app
        with TestClient(app):
            from forge.api.main import get_graph_store
            store = get_graph_store()
            assert store is not None

    def test_bootstrap_not_skipped_saves_graph(self):
        """When bootstrap_graph returns skipped=False, graph_store.save is called."""
        with patch("forge.api.main.GraphStore") as mock_store_cls, \
             patch("forge.api.main.GraphEngine") as mock_engine_cls, \
             patch("forge.api.main.bootstrap_graph", return_value={"skipped": False}) as mock_bootstrap, \
             patch("forge.api.main.GuardrailsEngine"), \
             patch("forge.api.main.start_scheduler"), \
             patch("forge.api.main.stop_scheduler"):

            mock_store = MagicMock()
            mock_store.save = MagicMock()
            mock_store_cls.return_value = mock_store

            mock_engine = MagicMock()
            mock_engine.node_count.return_value = 0
            mock_engine.edge_count.return_value = 0
            mock_engine.load = MagicMock()
            mock_engine.store = mock_store
            mock_engine_cls.return_value = mock_engine

            from forge.api.main import app
            with TestClient(app):
                pass

        mock_store.save.assert_called()

    def test_bootstrap_failure_is_non_fatal(self):
        """When bootstrap_graph raises, the app should still start."""
        with patch("forge.api.main.GraphStore") as mock_store_cls, \
             patch("forge.api.main.GraphEngine") as mock_engine_cls, \
             patch("forge.api.main.bootstrap_graph", side_effect=Exception("bootstrap failed")), \
             patch("forge.api.main.GuardrailsEngine"), \
             patch("forge.api.main.start_scheduler"), \
             patch("forge.api.main.stop_scheduler"):

            mock_store = MagicMock()
            mock_store_cls.return_value = mock_store

            mock_engine = MagicMock()
            mock_engine.node_count.return_value = 0
            mock_engine.edge_count.return_value = 0
            mock_engine.load = MagicMock()
            mock_engine.store = mock_store
            mock_engine_cls.return_value = mock_engine

            from forge.api.main import app
            with TestClient(app) as c:
                resp = c.get("/health")
                with patch("forge.core.qdrant_client.get_status", return_value="green"):
                    resp = c.get("/health")
            assert resp.status_code == 200

    def test_scheduler_start_failure_is_non_fatal(self):
        """When start_scheduler raises, the app should still start."""
        with patch("forge.api.main.GraphStore") as mock_store_cls, \
             patch("forge.api.main.GraphEngine") as mock_engine_cls, \
             patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
             patch("forge.api.main.GuardrailsEngine"), \
             patch("forge.api.main.start_scheduler", side_effect=Exception("scheduler failed")), \
             patch("forge.api.main.stop_scheduler"):

            mock_store = MagicMock()
            mock_store_cls.return_value = mock_store

            mock_engine = MagicMock()
            mock_engine.node_count.return_value = 0
            mock_engine.edge_count.return_value = 0
            mock_engine.load = MagicMock()
            mock_engine.store = mock_store
            mock_engine_cls.return_value = mock_engine

            from forge.api.main import app
            with TestClient(app) as c:
                with patch("forge.core.qdrant_client.get_status", return_value="green"):
                    resp = c.get("/health")
            assert resp.status_code == 200


# ===================================================================
# AuditMiddleware tests
# ===================================================================

class TestAuditMiddleware:
    def test_write_audit_failure_is_silent(self, client):
        """When the audit log write fails, the request should still succeed."""
        with patch("builtins.open", side_effect=OSError("disk full")), \
             patch("forge.core.qdrant_client.get_status", return_value="green"):
            resp = client.get("/health")
        assert resp.status_code == 200

    def test_write_audit_called_on_request(self, client):
        """Each request should trigger _write_audit."""
        with patch("forge.api.middleware.audit._write_audit") as mock_write, \
             patch("forge.core.qdrant_client.get_status", return_value="green"):
            client.get("/health")
        mock_write.assert_called_once()

    def test_audit_entry_has_expected_fields(self, client):
        """Audit entry should include method, path, status, and elapsed_ms."""
        captured = []

        def capture_entry(entry):
            captured.append(entry)

        with patch("forge.api.middleware.audit._write_audit", side_effect=capture_entry), \
             patch("forge.core.qdrant_client.get_status", return_value="green"):
            client.get("/health")

        assert len(captured) == 1
        entry = captured[0]
        assert entry["method"] == "GET"
        assert entry["path"] == "/health"
        assert entry["status"] == 200
        assert "elapsed_ms" in entry
        assert "timestamp" in entry



class TestTokenCoverage:
    def test_all_api_routes_protected_page_open(self, client):
        import forge.config as config
        with patch.object(config, "FORGE_API_TOKEN", "s3cret"):
            assert client.get("/api/experts").status_code == 401
            assert client.get("/api/search?q=x").status_code == 401
            assert client.post("/api/ingest/note", json={"text": "x", "entity": "y"}).status_code == 401
            assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 401
            assert client.get("/v1/models").status_code == 401
            assert client.get("/").status_code == 200

    def test_event_stream_query_token_only_for_events(self, client):
        import forge.config as config
        with patch.object(config, "FORGE_API_TOKEN", "s3cret"):
            assert client.get("/api/experts?token=s3cret").status_code == 401
            assert client.get("/api/events/recent?token=s3cret").status_code == 401
            assert client.get("/api/events?token=wrong").status_code == 401


class TestAuditRedaction:
    def test_token_query_param_masked(self):
        from forge.api.middleware.audit import _redact_query
        assert _redact_query("token=abc123") == "token=***"
        assert _redact_query("q=widget&TOKEN=s3cret&limit=5") == "q=widget&TOKEN=***&limit=5"
        assert _redact_query("q=token+limits") == "q=token+limits"
