#!/usr/bin/env python3
"""Command-line client for a running NeuralForge (stdlib only).

    python3 examples/kb.py search "alpha cutover"            [--expert alpha] [--limit 5]
    python3 examples/kb.py ask "When is the Alpha cutover and who owns it?"
    python3 examples/kb.py compare alpha team-b "rate limits" [--persist]
    python3 examples/kb.py judge "The Alpha cutover is in May"      [--expert alpha]
    python3 examples/kb.py contradictions                  [--topic cutover]
    python3 examples/kb.py scan "alpha cutover"
    python3 examples/kb.py communities
    python3 examples/kb.py rankings "gadget"
    python3 examples/kb.py note alpha "Go-live slipped to September" --type project
    python3 examples/kb.py upload ./design.docx --creator alpha
    python3 examples/kb.py sync
    python3 examples/kb.py health

Env: NEURALFORGE_URL (default http://127.0.0.1:8090), FORGE_API_TOKEN.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid

API = os.environ.get("NEURALFORGE_URL", "http://127.0.0.1:8090").rstrip("/")
TOKEN = os.environ.get("FORGE_API_TOKEN", "")


def request(method: str, path: str, body=None, params=None, raw: bytes | None = None, ctype=None):
    url = f"{API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", ctype or "application/json")
    if TOKEN:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as exc:
        sys.exit(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach {API}: {exc.reason}. Is `docker compose up -d` running?")


def show(obj):
    print(json.dumps(obj, indent=2, default=str))


def cmd_search(a):
    res = request("GET", "/api/search", params={"q": a.query, "limit": a.limit, "expert": a.expert})
    for i, r in enumerate(res["results"], 1):
        score = r.get("rerank_score", r.get("combined_score", r.get("score")))
        print(f"{i}. [{r['expert']}] {r['title']}  ({r['source']})  score={score:.3f}")
        print("   " + r["text"][:240].replace("\n", " "))


def cmd_ask(a):
    res = request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": a.question}],
                                                   "max_tokens": a.max_tokens})
    print(res["choices"][0]["message"]["content"])


def cmd_compare(a):
    show(request("POST", "/api/compare", {"a": a.a, "b": a.b, "topic": a.topic, "persist": a.persist}))


def cmd_judge(a):
    show(request("POST", "/api/judge", {"claim": a.claim, "expert": a.expert}))


def cmd_contradictions(a):
    show(request("GET", "/api/graph/contradictions", params={"topic": a.topic}))


def cmd_scan(a):
    show(request("POST", "/api/contradictions/scan", {"topic": a.topic}))


def cmd_communities(a):
    res = request("GET", "/api/graph/communities")
    for cid, members in sorted(res["communities"].items(), key=lambda kv: -len(kv[1])):
        names = ", ".join(f"{m['name']} ({m['node_type']})" for m in members if m["node_type"] != "document")
        docs = sum(1 for m in members if m["node_type"] == "document")
        print(f"community {cid}: {names or '-'}  [+{docs} documents]")


def cmd_rankings(a):
    for r in request("GET", "/api/graph/rankings", params={"topic": a.topic})["rankings"]:
        print(f"{r['score']:.4f}  {r['expert_name']}  (topic edges: {r['edge_count']})")


def cmd_note(a):
    show(request("POST", "/api/ingest/note", {"entity": a.entity, "text": a.text,
                                              "entity_type": a.type, "title": a.title}))


def cmd_upload(a):
    boundary = uuid.uuid4().hex
    name = os.path.basename(a.path)
    with open(a.path, "rb") as fh:
        content = fh.read()
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="creator"\r\n\r\n{a.creator}\r\n'.encode(),
        (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
         f'Content-Type: {mimetypes.guess_type(name)[0] or "application/octet-stream"}\r\n\r\n').encode(),
        content, f"\r\n--{boundary}--\r\n".encode(),
    ]
    show(request("POST", "/api/ingest/documents", raw=b"".join(parts),
                 ctype=f"multipart/form-data; boundary={boundary}"))


def cmd_sync(a):
    show(request("POST", "/api/ingest/folder/sync"))


def cmd_health(a):
    show(request("GET", "/health"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--expert"); p.add_argument("--limit", type=int, default=5); p.set_defaults(fn=cmd_search)
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("--max-tokens", type=int, default=800); p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b"); p.add_argument("topic"); p.add_argument("--persist", action="store_true"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("judge"); p.add_argument("claim"); p.add_argument("--expert"); p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("contradictions"); p.add_argument("--topic"); p.set_defaults(fn=cmd_contradictions)
    p = sub.add_parser("scan"); p.add_argument("topic"); p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("communities"); p.set_defaults(fn=cmd_communities)
    p = sub.add_parser("rankings"); p.add_argument("topic"); p.set_defaults(fn=cmd_rankings)
    p = sub.add_parser("note"); p.add_argument("entity"); p.add_argument("text"); p.add_argument("--type", default="concept"); p.add_argument("--title"); p.set_defaults(fn=cmd_note)
    p = sub.add_parser("upload"); p.add_argument("path"); p.add_argument("--creator", default="upload"); p.set_defaults(fn=cmd_upload)
    p = sub.add_parser("sync"); p.set_defaults(fn=cmd_sync)
    p = sub.add_parser("health"); p.set_defaults(fn=cmd_health)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
