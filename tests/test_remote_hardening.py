"""Regression tests for defects found while verifying the hosted-API (remote) mode.

1. /health must not call the model endpoints one after another, and the Docker
   HEALTHCHECK must not drive those authenticated calls every 30 seconds.
2. Host-side .env parsing (check_env.sh, scripts/smoke_test.py) must agree with
   Docker Compose, including inline comments (the style .env.example shows).
3. The smoke test must not fail a valid embedding service whose vectors are not
   unit length (Qdrant's Cosine metric normalizes on upload).
"""
import asyncio
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Health probe cost and latency
# ---------------------------------------------------------------------------

def test_dockerfile_healthcheck_does_not_call_model_endpoints():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    healthcheck = re.search(r"HEALTHCHECK(?:[^\n]*\\\n)*[^\n]*", text)
    assert healthcheck, "Dockerfile has no HEALTHCHECK"
    assert "/health" not in healthcheck.group(0), (
        "HEALTHCHECK must use a cheap route: /health pings every model endpoint with the API key"
    )


def test_health_pings_models_concurrently():
    from forge.api.main import app

    async def slow_ping(url=None):
        await asyncio.sleep(0.3)
        return True

    import forge.config as config
    with patch("forge.core.qdrant_client.get_status", return_value="green"), \
         patch("forge.core.llm_client.ping", side_effect=slow_ping), \
         patch.object(config, "RERANK_ENABLED", True):
        with TestClient(app) as client:
            start = time.perf_counter()
            data = client.get("/health").json()
            elapsed = time.perf_counter() - start
    assert data["services"]["models"] == {"llm": True, "embedding": True, "reranker": True}
    # Sequential would take ~0.9 s; concurrent takes ~0.3 s.
    assert elapsed < 0.7, f"/health took {elapsed:.2f}s: model pings are not concurrent"


# ---------------------------------------------------------------------------
# 2. .env parsing agrees with Docker Compose
# ---------------------------------------------------------------------------

ENV_FILE = (
    "AI_BACKEND=remote\n"
    "EMBED_DIM=1536           # set to your model's size\n"
    "RERANK_ENABLED=true     # my API has rerank\n"
    'LLM_URL="https://ai.example.com"\n'
    "AI_API_KEY='k-123'\n"
    'QUOTED_HASH="a # b"   # trailing comment\n'
    "BARE_HASH=ab#cd\n"
)
EXPECTED = {
    "EMBED_DIM": "1536",
    "RERANK_ENABLED": "true",
    "LLM_URL": "https://ai.example.com",
    "AI_API_KEY": "k-123",
    "QUOTED_HASH": "a # b",
    "BARE_HASH": "ab#cd",
}


@pytest.fixture
def sandbox(tmp_path):
    """A copy of the scripts next to a throwaway .env (never touches the real one)."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "smoke_test.py", tmp_path / "scripts" / "smoke_test.py")
    shutil.copy(ROOT / "check_env.sh", tmp_path / "check_env.sh")
    (tmp_path / ".env").write_text(ENV_FILE, encoding="utf-8")
    return tmp_path


def _clean_env():
    import os
    return {"PATH": os.environ["PATH"], "HOME": str(Path.home())}


def test_smoke_test_parses_inline_comments(sandbox):
    code = (
        "import sys; sys.path.insert(0, 'scripts'); import smoke_test as m, os; "
        "print(m.EMBED_DIM, m.RERANK_ENABLED, os.environ['AI_API_KEY'], os.environ['QUOTED_HASH'], os.environ['BARE_HASH'])"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=sandbox, env=_clean_env(),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split(None, 3)[:3] == ["1536", "True", "k-123"]
    assert out.stdout.strip().endswith("a # b ab#cd")


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("name,expected", sorted(EXPECTED.items()))
def test_check_env_getv_parses_inline_comments(sandbox, name, expected):
    script = f'eval "$(sed -n "/^getv()/,/^}}/p" check_env.sh)"; printf "%s" "$(getv {name})"'
    out = subprocess.run(["bash", "-c", script], cwd=sandbox, env=_clean_env(),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout == expected


# ---------------------------------------------------------------------------
# 3. Smoke test and non-unit-length embeddings
# ---------------------------------------------------------------------------

def test_smoke_test_accepts_non_normalized_embeddings(sandbox):
    code = (
        "import sys; sys.path.insert(0, 'scripts'); import smoke_test as m; "
        "m.call = lambda *a, **k: {'data': [{'index': 0, 'embedding': [3.0, 4.0]}]}; "
        "m.EMBED_DIM = 2; ok, detail = m.embedding_shape(); print(ok)"
    )
    (sandbox / ".env").write_text("", encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=sandbox, env=_clean_env(),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


def test_smoke_test_still_rejects_wrong_dimension(sandbox):
    code = (
        "import sys; sys.path.insert(0, 'scripts'); import smoke_test as m; "
        "m.call = lambda *a, **k: {'data': [{'index': 0, 'embedding': [1.0, 0.0, 0.0]}]}; "
        "m.EMBED_DIM = 2; ok, detail = m.embedding_shape(); print(ok)"
    )
    (sandbox / ".env").write_text("", encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=sandbox, env=_clean_env(),
                         capture_output=True, text=True)
    assert out.stdout.strip() == "False"
