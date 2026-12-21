#!/usr/bin/env python3
"""End-to-end smoke test for a live Work Brain Trust stack (stdlib only).

Run after ``docker compose up -d`` (and ``scripts/models.sh start`` in local mode):

    python3 scripts/smoke_test.py            # model endpoints + API (read-only)
    python3 scripts/smoke_test.py --write    # also ingests 1 note about entity "nf-smoke-test"
    python3 scripts/smoke_test.py --models-only

With AI_BACKEND=remote it reads the repository's ``.env`` (without overriding the
environment) and tests the organization's endpoints with AI_API_KEY.  With the
default local backend it tests llama-servers on 127.0.0.1:8080-8082.

Checks the items the unit tests cannot (see docs/SPEC.md section 7 and docs/TESTING.md):
  * embedding dimension matches EMBED_DIM, query/document ordering works
  * reranker ranks a relevant passage above an irrelevant one (when reranking is enabled)
  * the chat model returns parseable JSON with no reasoning text; tokens/sec when reported
  * API /health is healthy and the container reaches the model endpoints
  * (--write) note ingest -> search -> judge round trip

Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request


def _env_value(raw: str) -> str:
    """Value of a .env line the way Docker Compose reads it.

    A quoted value keeps everything inside the quotes (including "#"); an unquoted
    value ends at whitespace followed by "#" (an inline comment).
    """
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end != -1:
            return raw[1:end]
    return re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def _load_dotenv(path: str) -> None:
    """Load KEY=VALUE lines from *path* into os.environ without overriding it."""
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), _env_value(value))


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


BACKEND = os.environ.get("AI_BACKEND", "local").strip().lower()
REMOTE = BACKEND == "remote"
API_KEY = os.environ.get("AI_API_KEY", "").strip()
AUTH_HEADER = os.environ.get("AI_AUTH_HEADER", "Authorization").strip() or "Authorization"
HEALTH_PATH = os.environ.get("AI_HEALTH_PATH", "/v1/models" if REMOTE else "/health")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.6-35b-a3b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding-4b")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "qwen3-reranker-0.6b")
RERANK_ENABLED = _flag("RERANK_ENABLED", "true")
SEND_TEMPLATE_KWARGS = _flag("LLM_SEND_TEMPLATE_KWARGS", "false" if REMOTE else "true")

# Model URLs: SMOKE_* wins; remote mode then uses the app's own LLM_URL/EMBED_URL/RERANK_URL;
# local mode uses the llama-servers published on this machine.
LLM = os.environ.get("SMOKE_LLM_URL") or (os.environ.get("LLM_URL", "") if REMOTE else "http://127.0.0.1:8080")
EMBED = os.environ.get("SMOKE_EMBED_URL") or (os.environ.get("EMBED_URL", "") if REMOTE else "http://127.0.0.1:8081")
RERANK = os.environ.get("SMOKE_RERANK_URL") or (os.environ.get("RERANK_URL", "") if REMOTE else "http://127.0.0.1:8082")
API = os.environ.get("SMOKE_API_URL", "http://127.0.0.1:8090")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "2560"))
TOKEN = os.environ.get("FORGE_API_TOKEN", "")
INSTRUCTION = os.environ.get(
    "EMBED_QUERY_INSTRUCTION",
    "" if REMOTE else "Given a question about work projects, people, systems or decisions, "
                      "retrieve passages that answer it",
)

results: list[tuple[str, bool, str]] = []


def call(url: str, body=None, timeout=300, auth=False, model=False):
    """JSON request. ``auth`` sends FORGE_API_TOKEN (the app); ``model`` sends AI_API_KEY."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if auth and TOKEN:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    if model and API_KEY:
        req.add_header(AUTH_HEADER, f"Bearer {API_KEY}" if AUTH_HEADER.lower() == "authorization" else API_KEY)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"null")


def check(name: str, fn):
    try:
        ok, detail = fn()
    except urllib.error.URLError as exc:
        ok, detail = False, f"unreachable: {exc.reason if hasattr(exc, 'reason') else exc}"
    except Exception as exc:  # noqa: BLE001 - report every failure, keep going
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# --- model servers -------------------------------------------------------

def servers_up():
    targets = [("llm", LLM), ("embed", EMBED)] + ([("rerank", RERANK)] if RERANK_ENABLED else [])
    down = []
    for name, url in targets:
        if not url:
            down.append(f"{name} (URL not set)")
            continue
        try:
            call(f"{url.rstrip('/')}{HEALTH_PATH}", timeout=5, model=True)
        except Exception:  # noqa: BLE001 - any failure to answer means the service is down
            down.append(name)
    return not down, "all healthy" if not down else f"down: {', '.join(down)}"


def embedding_shape():
    data = call(f"{EMBED}/v1/embeddings", {"input": ["hello world"], "model": EMBED_MODEL},
                model=True)["data"][0]["embedding"]
    norm = math.sqrt(sum(v * v for v in data))
    # Unit length is informational: Qdrant's Cosine metric normalizes vectors on upload.
    ok = len(data) == EMBED_DIM
    return ok, f"dim={len(data)} (expected {EMBED_DIM}), L2 norm={norm:.4f} (informational)"


def embedding_retrieval():
    q = (f"Instruct: {INSTRUCTION}\nQuery:Who owns the gizmo service?" if INSTRUCTION
         else "Who owns the gizmo service?")
    docs = ["Sample Owner owns the gizmo service and its on-call rotation.",
            "The cafeteria on floor 3 opens at 8am on weekdays."]
    resp = call(f"{EMBED}/v1/embeddings", {"input": [q] + docs, "model": EMBED_MODEL}, model=True)
    vecs = [d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"])]
    rel, irr = cos(vecs[0], vecs[1]), cos(vecs[0], vecs[2])
    return rel > irr + 0.05, f"relevant={rel:.3f} irrelevant={irr:.3f}"


def rerank_order():
    res = call(f"{RERANK}/v1/rerank", {
        "model": RERANK_MODEL,
        "query": "When is the Alpha cutover?",
        "documents": ["Lunch menu for Friday: tacos.", "The Alpha cutover is scheduled for May 12."],
    }, model=True)["results"]
    scores = {r["index"]: r["relevance_score"] for r in res}
    return scores.get(1, -1e9) > scores.get(0, 1e9), f"relevant={scores.get(1)} irrelevant={scores.get(0)}"


def llm_json():
    t0 = time.time()
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content":
                      'Return a JSON object {"answer": <the capital of France>, "confidence": 0-1}.'}],
        "max_tokens": 200, "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    if SEND_TEMPLATE_KWARGS:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    resp = call(f"{LLM}/v1/chat/completions", payload, model=True)
    elapsed = time.time() - t0
    content = resp["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    thinking = "<think>" in content or bool(resp["choices"][0]["message"].get("reasoning_content"))
    tps = (resp.get("timings") or {}).get("predicted_per_second")
    ok = "paris" in str(parsed.get("answer", "")).lower() and not thinking
    return ok, (f"answer={parsed.get('answer')!r}, thinking_leaked={thinking}, "
                f"{elapsed:.1f}s, gen={tps:.1f} tok/s" if tps else f"{elapsed:.1f}s")


# --- API ------------------------------------------------------------------

def api_health():
    h = call(f"{API}/health", timeout=15)
    return h["status"] == "healthy", f"status={h['status']} problems={h.get('problems')} models={h['services']['models']}"


def api_write_roundtrip():
    call(f"{API}/api/ingest/note", {
        "entity": "nf-smoke-test", "entity_type": "project", "title": "smoke test plan",
        "text": "The nf-smoke-test project launch is scheduled for 14 March 2031 and is owned by the platform team.",
        "check_contradictions": False,
    }, auth=True)
    hits = call(f"{API}/api/search?q=nf-smoke-test+launch+date&limit=3&expert=nf-smoke-test", auth=True)["results"]
    if not hits:
        return False, "note not found by search"
    verdict = call(f"{API}/api/judge", {"claim": "The nf-smoke-test launch is in March 2031",
                                        "expert": "nf-smoke-test"}, auth=True)
    ok = verdict.get("verdict") == "supported"
    return ok, (f"search top={hits[0]['title']!r} rerank={hits[0].get('rerank_score')}, "
                f"judge={verdict.get('verdict')} ({verdict.get('explanation', '')[:80]})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="ingest test notes (entity nf-smoke-test)")
    ap.add_argument("--models-only", action="store_true")
    args = ap.parse_args()

    check("model servers", servers_up)
    check("embedding dimension", embedding_shape)
    check("embedding query/doc ordering", embedding_retrieval)
    if RERANK_ENABLED:
        check("reranker ordering", rerank_order)
    check("LLM JSON, no reasoning text", llm_json)
    if not args.models_only:
        check("API health (container -> model endpoints)", api_health)
        if args.write:
            check("note -> search -> judge", api_write_roundtrip)

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if args.write:
        print("The test note was stored under entity 'nf-smoke-test' (data volume: /app/data/notes/nf-smoke-test).")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
