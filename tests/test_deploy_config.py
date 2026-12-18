"""Deployment files: the security and dependency properties they must keep."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _compose(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text())


class TestQdrantExposure:
    """Qdrant has no authentication, so a browser must not be able to reach it (audit #4)."""

    def test_qdrant_port_is_not_published_by_default(self):
        assert "ports" not in _compose("docker-compose.yml")["services"]["qdrant"]

    def test_qdrant_cors_is_disabled(self):
        env = _compose("docker-compose.yml")["services"]["qdrant"]["environment"]
        assert env["QDRANT__SERVICE__ENABLE_CORS"] == "false"

    def test_opt_in_override_publishes_loopback_only(self):
        ports = _compose("docker-compose.qdrant-port.yml")["services"]["qdrant"]["ports"]
        assert ports == ["127.0.0.1:6333:6333"]


class TestRequirements:
    def test_scipy_is_pinned_for_networkx_pagerank(self):
        """NetworkX PageRank imports scipy at call time (audit #25)."""
        lines = (ROOT / "requirements.txt").read_text().splitlines()
        assert any(line.startswith("scipy==") for line in lines)


class TestRestoreProcedure:
    """Shutdown saves the in-memory graph, so restore must stop the API first (audit #27)."""

    def test_restore_stops_the_api_before_copying(self):
        text = (ROOT / "docs" / "OPERATIONS.md").read_text()
        restore = text[text.index("Restore:"):text.index("## Remove a note or entity")]
        assert restore.index("docker compose stop neuralforge") < restore.index("docker cp ")
        assert "docker compose restart neuralforge" not in restore
        assert "knowledge_manifest.json" in restore
