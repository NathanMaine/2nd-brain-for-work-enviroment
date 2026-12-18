#!/usr/bin/env python3
"""End-to-end test of the stack in Docker, with a stand-in model server (stdlib only).

    python3 scripts/container_test/run.py                    # build, test, remove
    python3 scripts/container_test/run.py --keep             # leave the stack running
    python3 scripts/container_test/run.py --down             # remove a kept stack
    python3 scripts/container_test/run.py --skip-unit-tests

Builds the working tree with docker-compose.yml as the separate compose project
"nfsmoke" (its own containers, volumes and port). Your .env, data/ and any other
containers are not used. No model service is called, so this says nothing about
answer quality; scripts/smoke_test.py tests a real installation.

Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROJECT = "nfsmoke"
IMAGE = "nfsmoke-app:test"
API = "nfsmoke-api"
LABEL = f"com.docker.compose.project={PROJECT}"
WORK_PREFIX = "nfsmoke-run-"

RESULTS: list[bool] = []


def check(name: str, ok, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    kwargs.setdefault("timeout", 900)
    return subprocess.run(args, capture_output=True, text=True, **kwargs)


def require(result: subprocess.CompletedProcess, what: str) -> str:
    if result.returncode:
        raise RuntimeError(f"{what} failed:\n{(result.stdout + result.stderr)[-2000:]}")
    return result.stdout


def leftovers() -> list[str]:
    """Containers and volumes of an earlier run."""
    found = require(run(["docker", "ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Names}}"]), "docker ps")
    found += require(run(["docker", "volume", "ls", "--filter", f"label={LABEL}", "--format", "{{.Name}}"]),
                     "docker volume ls")
    return found.split()


def remove_stack() -> None:
    for kind, listing, removal in (
        ("containers", ["docker", "ps", "-aq"], ["docker", "rm", "-f"]),
        ("volumes", ["docker", "volume", "ls", "-q"], ["docker", "volume", "rm"]),
        ("networks", ["docker", "network", "ls", "-q"], ["docker", "network", "rm"]),
    ):
        ids = require(run(listing + ["--filter", f"label={LABEL}"]), f"listing {kind}").split()
        if ids:
            require(run(removal + ids), f"removing {kind}")
    if run(["docker", "image", "inspect", IMAGE]).returncode == 0:
        require(run(["docker", "rmi", IMAGE]), "removing the test image")


def lock_or_none():
    """An exclusive lock, so two runs cannot share (and remove) one stack."""
    handle = open(Path(tempfile.gettempdir()) / "nfsmoke.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def port_is_free(port: int) -> bool:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def remove_work_dirs() -> None:
    """Delete the temporary copies that --keep runs leave behind."""
    for path in Path(tempfile.gettempdir()).glob(f"{WORK_PREFIX}*"):
        shutil.rmtree(path, ignore_errors=True)


def copy_tree(dest: Path) -> None:
    """Copy tracked and untracked, not ignored, files. Never .env."""
    listing = require(run(["git", "ls-files", "-z", "-co", "--exclude-standard"], cwd=REPO), "git ls-files")
    for name in filter(None, listing.split("\0")):
        source = REPO / name
        secret = source.name.startswith(".env") and source.name != ".env.example"
        if secret or source.is_symlink() or not source.is_file():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


class Stack:
    """The running test stack and the ways to talk to it."""

    def __init__(self, work: Path, port: int):
        self.work = work
        self.src = work / "src"
        self.kb = work / "knowledge"
        self.base = f"http://127.0.0.1:{port}"
        # Only what docker needs: a shell variable or .env must not reach the stack.
        keep = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")
        self.env = {key: os.environ[key] for key in keep if key in os.environ}
        self.env.update(SMOKE_PORT=str(port), KNOWLEDGE_HOST_DIR=str(self.kb),
                        SMOKE_STUB=str(self.src / "scripts/container_test/stub.py"))

    def compose(self, *args: str) -> subprocess.CompletedProcess:
        return run(["docker", "compose", "-p", PROJECT, "--env-file", os.devnull,
                    "--project-directory", str(self.src),
                    "-f", str(self.src / "docker-compose.yml"),
                    "-f", str(self.src / "scripts/container_test/compose.yml"), *args], env=self.env)

    def inside(self, code: str) -> str:
        """Run Python in the app container and return what it prints."""
        return require(self.compose("exec", "-T", "neuralforge", "python", "-c", code), "exec")

    def call(self, method, path, body=None, headers=None, timeout=900, raw=False):
        headers = dict(headers or {})
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.base + path, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode()
                return response.status, text if raw else json.loads(text)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()

    def upload(self, path, filename, content: bytes, **fields):
        boundary = uuid.uuid4().hex
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                 for k, v in fields.items()]
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                     f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
                     + content + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        return self.call("POST", path, b"".join(parts),
                         {"Content-Type": f"multipart/form-data; boundary={boundary}"})

    def stored(self, source: str) -> list[str]:
        """Texts of every passage stored for *source*, read from Qdrant itself."""
        return json.loads(self.inside(f"""
import httpx, json
body = {{"limit": 500, "with_payload": True,
        "filter": {{"must": [{{"key": "source", "match": {{"value": {source!r}}}}}]}}}}
out = []
while True:
    r = httpx.post("http://qdrant:6333/collections/neuralforge/points/scroll", json=body, timeout=60)
    r.raise_for_status()
    res = r.json()["result"]
    out += [(p["payload"].get("chunk_index", 0), p["payload"]["text"]) for p in res["points"]]
    if res.get("next_page_offset") is None:
        break
    body["offset"] = res["next_page_offset"]
print(json.dumps([t for _, t in sorted(out)]))
"""))

    def contradictions(self) -> int:
        return self.call("GET", "/api/graph/contradictions")[1]["count"]

    def model_stats(self) -> dict:
        return json.loads(self.inside("import httpx; print(httpx.get('http://stub:9000/_stats').text)"))

    def wait_up(self) -> bool:
        for _ in range(90):
            try:
                if self.call("GET", "/", raw=True, timeout=5)[0] == 200:
                    return True
            except OSError:
                pass  # not listening yet
            time.sleep(1)
        return False


def check_access(s: Stack) -> None:
    status, health = s.call("GET", "/health")
    check("health reports healthy with Qdrant", status == 200 and health["status"] == "healthy")
    status, page = s.call("GET", "/", raw=True)
    check("dashboard page is served", status == 200 and "<html" in page.lower(), f"HTTP {status}")
    ports = require(s.compose("ps", "--format", "{{.Name}} {{.Ports}}"), "compose ps")
    check("Qdrant port is not published on this computer",
          "nfsmoke-qdrant" in ports and not re.search(r"nfsmoke-qdrant.*->", ports))
    cors = s.inside("""
import httpx
r = httpx.get('http://qdrant:6333/collections', headers={'Origin': 'http://evil.example'})
print(r.headers.get('access-control-allow-origin'))""").strip()
    check("Qdrant sends no CORS permission", cors == "None", cors)
    check("foreign Host header is refused",
          s.call("GET", "/api/experts", headers={"Host": "evil.example"})[0] == 403)
    check("cross-site write is refused",
          s.call("POST", "/api/ingest/note", {"text": "x", "entity": "x"},
                 {"Sec-Fetch-Site": "cross-site"})[0] == 403)


def check_content(s: Stack) -> None:
    note = 'Owner Raj, phone 555-123-4567, mail raj@example.com. She said "go".\n\n  indented: kept'
    status, body = s.call("POST", "/api/ingest/note", {"text": note, "entity": "nf-smoke"})
    texts = s.stored(body["path"]) if status == 200 else []
    check("note is stored verbatim (no redaction)", any(note in t for t in texts), f"HTTP {status}")
    status, body = s.call("GET", "/api/search?q=Owner+Raj+phone&limit=5")
    check("search returns the note verbatim",
          status == 200 and any(note in hit["text"] for hit in body["results"]), f"HTTP {status}")

    jsonl = (json.dumps({"author": "carol", "message": "I approve the change"}) + "\n"
             + json.dumps({"before": {"limit": 5, "unit": "GB"}, "after": {"limit": 9, "unit": "TB"}}))
    status, _ = s.upload("/api/ingest/conversations", "records.jsonl", jsonl.encode(), creator="smoke")
    texts = s.stored("records.jsonl")
    check("JSONL record without a role gets no invented speaker",
          len(texts) == 1 and texts[0].startswith("author: carol\nmessage: I approve the change\n\n"),
          f"HTTP {status}")
    check("nested JSON keeps which value belongs where", texts and texts[0].endswith(
        "before.limit: 5\nbefore.unit: GB\nafter.limit: 9\nafter.unit: TB"))

    status, _ = s.call("POST", "/api/ingest/auto-capture", {"source": "capture-smoke", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "alpha part"}]},
        {"role": "assistant", "content": None,
         "tool_calls": [{"function": {"name": "kubectl", "arguments": "get pods"}}]}]})
    text = "\n".join(s.stored("capture-smoke"))
    check("auto-capture keeps content parts and tool calls",
          all(w in text for w in ("alpha part", "kubectl", "get pods")), f"HTTP {status}")


# Both spreadsheets are built in the container, which has openpyxl.
_WORKBOOKS = """
import base64, io, json, re, zipfile, openpyxl

def saved(wb):
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()

wb = openpyxl.Workbook()
wb.active.append(["id", "owner"])
for i in range(3000):
    wb.active.append([i, f"person{i}"])
with zipfile.ZipFile(io.BytesIO(saved(wb))) as src:
    parts = {n: src.read(n) for n in src.namelist()}
sheet = "xl/worksheets/sheet1.xml"
parts[sheet], count = re.subn(rb'<dimension ref="[^"]+"', b'<dimension ref="A1:A3"', parts[sheet])
assert count == 1
stale = io.BytesIO()
with zipfile.ZipFile(stale, "w") as z:
    for name, data in parts.items():
        z.writestr(name, data)

wb = openpyxl.Workbook(write_only=True)
ws = wb.create_sheet("Tasks")
for row in (["Q3 status"], ["item", "owner", "status"], ["ship", "Raj", "open"]):
    ws.append(row)
print(json.dumps([base64.b64encode(b).decode() for b in (stale.getvalue(), saved(wb))]))
"""


def check_files(s: Stack) -> None:
    stale, titled = (base64.b64decode(b) for b in json.loads(s.inside(_WORKBOOKS)))
    status, body = s.upload("/api/ingest/documents", "stale.xlsx", stale, creator="smoke")
    text = "\n".join(s.stored("stale.xlsx")) + "\n"
    missing = sum(f"id: {i}; owner: person{i}\n" not in text for i in range(3000))
    check("Excel: all 3,000 rows stored despite a wrong stored size", status == 200 and missing == 0,
          f"missing {missing}")
    s.upload("/api/ingest/documents", "title.xlsx", titled)
    text = "\n".join(s.stored("title.xlsx"))
    check("Excel: columns under a title row are kept", all(w in text for w in ("ship", "Raj", "open")))
    s.upload("/api/ingest/documents", "extra.csv", b"name,owner\nsvc,bob,EXTRA-CELL\n")
    check("CSV cells past the header are kept", "EXTRA-CELL" in "\n".join(s.stored("extra.csv")))
    s.upload("/api/ingest/documents", "utf16.txt", "Zürich café notes".encode("utf-16"))
    check("UTF-16 text file is read", "Zürich café notes" in "\n".join(s.stored("utf16.txt")))


def check_chat(s: Stack) -> None:
    question = "What did raj@example.com say? Card 4111 1111 1111 1111."
    status, body = s.call("POST", "/v1/chat/completions",
                          {"messages": [{"role": "user", "content": question}]})
    check("chat proxy answers through the model endpoint",
          status == 200 and "stub answer" in json.dumps(body), f"HTTP {status}")
    check("the model receives the question as written",
          question in s.model_stats()["last_chat"].get("prompt", ""))
    s.call("POST", "/v1/chat/completions",
           {"messages": [{"role": "user", "content": "What is Owner Raj's phone?"}]})
    check("stored content reaches the model with a question",
          "555-123-4567" in s.model_stats()["last_chat"].get("prompt", ""))
    status, body = s.call("POST", "/v1/chat/completions",
                          {"stream": True, "messages": [{"role": "user", "content": "hello"}]}, raw=True)
    check("streaming chat works", status == 200 and "stub answer" in body and "[DONE]" in body)


def _big_document(appendix: str = "") -> str:
    """Over 10,000 passages, with the contradicted claim near the end.

    The claim is not among the first passages, so a re-check only keeps the
    conflict by reading the whole document back.
    """
    lines = [f"inventory row {i} widget{i} bin{i % 97} shelf{i % 13}. " for i in range(240_000)]
    cut = int(len(lines) * 0.95)
    claim = "The alpha launch date is March. " * 40
    return "".join(lines[:cut]) + claim + "".join(lines[cut:]) + appendix


class Monitor:
    """Sample memory and dashboard response while a sync runs."""

    def __init__(self, stack: Stack):
        self.stack, self.stop = stack, threading.Event()
        self.peak_mib, self.slowest, self.failures = 0.0, 0.0, 0
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._memory, self._ping)]

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for thread in self.threads:
            thread.join()

    def _memory(self):
        units = {"GiB": 1024, "MiB": 1, "KiB": 1 / 1024, "B": 0}
        while not self.stop.is_set():
            out = run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", API]).stdout
            match = re.match(r"([\d.]+)(\w+)", out.strip())
            if match:
                self.peak_mib = max(self.peak_mib, float(match[1]) * units[match[2]])
            self.stop.wait(1)

    def _ping(self):
        while not self.stop.is_set():
            began = time.time()
            try:
                if self.stack.call("GET", "/api/experts", timeout=30, raw=True)[0] != 200:
                    self.failures += 1
            except (OSError, ValueError, http.client.HTTPException):
                self.failures += 1
            self.slowest = max(self.slowest, time.time() - began)
            self.stop.wait(1)


def check_large_document(s: Stack) -> None:
    (s.kb / "a_big.txt").write_text(_big_document())
    (s.kb / "b.txt").write_text("The alpha launch date is June.\n")
    with Monitor(s) as monitor:
        began = time.time()
        status, first = s.call("POST", "/api/ingest/folder/sync")
        seconds = time.time() - began
        passages = len(s.stored("a_big.txt"))
        check("folder sync stores the large file",
              status == 200 and not first["errors"] and passages > 10_000,
              f"{passages} passages in {seconds:.0f}s")
        check("contradiction is found", s.contradictions() == 1, f"{s.contradictions()} listed")

        (s.kb / "a_big.txt").write_text(_big_document("\nunrelated appendix\n"))
        status, second = s.call("POST", "/api/ingest/folder/sync")
        check("an edited file is indexed again",
              status == 200 and second["updated"] == 1
              and "unrelated appendix" in s.stored("a_big.txt")[-1])
        check("contradiction survives an unrelated edit",
              status == 200 and not second["errors"] and s.contradictions() == 1,
              f"{s.contradictions()} listed")
    for wording, expected, name in (
        ("March", 0, "contradiction closes when a file no longer disagrees"),
        ("June", 1, "contradiction returns when the file disagrees again"),
    ):
        (s.kb / "b.txt").write_text(f"The alpha launch date is {wording}.\n")
        status, body = s.call("POST", "/api/ingest/folder/sync")
        check(name, status == 200 and not body["errors"] and s.contradictions() == expected,
              f"{s.contradictions()} listed")
    count, ordered = json.loads(s.inside("""
import json
from forge.core import qdrant_client as q
from forge.ingest.upserter import document_id_for
c = q.get_document_chunks(document_id_for('knowledge:a_big.txt'))
print(json.dumps([len(c), [x['payload']['chunk_index'] for x in c] == list(range(len(c)))]))"""))
    total = len(s.stored("a_big.txt"))
    check("re-check reads every passage from Qdrant", count == total > 10_000 and ordered,
          f"read {count} of {total}")
    state = require(run(["docker", "inspect", "-f", "{{.State.OOMKilled}} {{.State.Running}}", API]),
                    "docker inspect").strip()
    check("app was not killed for memory (3 GB limit, no swap)",
          state == "false true" and monitor.peak_mib > 0, f"peak {monitor.peak_mib:.0f} MiB")
    check("dashboard keeps answering during the sync", not monitor.failures and monitor.slowest < 5,
          f"slowest {monitor.slowest:.1f}s, {monitor.failures} failed")


def check_operations(s: Stack) -> None:
    require(s.compose("restart", "neuralforge"), "restart")
    check("app comes back after a restart", s.wait_up())
    check("graph survives the restart", s.contradictions() == 1)
    embedded = s.model_stats()["embedded"]
    status, again = s.call("POST", "/api/ingest/folder/sync")
    check("unchanged files are not embedded again",
          status == 200 and not again["errors"] and again["unchanged"] == 2
          and not again["added"] and not again["updated"]
          and s.model_stats()["embedded"] == embedded)

    # The restore steps in docs/OPERATIONS.md, with this stack's container name
    backup = s.work / "backup"
    status_before, before = s.call("GET", "/api/graph/stats")
    steps = [s.compose("cp", "neuralforge:/app/data", str(backup)),
             s.compose("stop", "neuralforge"),
             s.compose("run", "--rm", "--no-deps", "-u", "root", "neuralforge",
                       "sh", "-c",  # fails unless the graph was there and is now gone
                       'test -n "$(ls /app/data/graph)" && rm -rf /app/data/graph/* '
                       '&& test -z "$(ls -A /app/data/graph)"'),
             run(["docker", "cp", f"{backup}/.", f"{API}:/app/data"]),
             s.compose("run", "--rm", "--no-deps", "-u", "root", "neuralforge",
                       "chown", "-R", "forge:forge", "/app/data"),
             s.compose("start", "neuralforge")]
    failed = [step.stderr[-200:] for step in steps if step.returncode]
    check("documented backup and restore commands run", not failed, "; ".join(failed))
    up = s.wait_up()
    status_after, after = s.call("GET", "/api/graph/stats")
    check("restored app has the same graph",
          up and status_before == status_after == 200 and after == before and s.contradictions() == 1)

    (s.kb / "b.txt").unlink()
    s.call("POST", "/api/ingest/folder/sync")
    check("deleting a file removes its passages and its contradiction",
          s.stored("b.txt") == [] and s.contradictions() == 0, f"{s.contradictions()} listed")


def check_unit_tests(s: Stack) -> None:
    """The test suite on Linux. test_docs.py needs git, which the image lacks."""
    result = run(["docker", "run", "--rm", "--network", "none", "--name", f"{PROJECT}-tests",
                  "--label", LABEL, "-v", f"{s.src}:/src:ro", IMAGE, "sh", "-c",
                  "cp -r /src /tmp/w && cd /tmp/w && python -m pytest tests -q "
                  "-p no:cacheprovider -W ignore --ignore=tests/test_docs.py"])
    lines = result.stdout.strip().splitlines()
    check("test suite passes on Linux (without test_docs.py)", result.returncode == 0,
          lines[-1] if lines else result.stderr[-300:])
    if result.returncode:
        print("\n".join(lines[-30:]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=18090, help="local port for the test API (18090)")
    parser.add_argument("--keep", action="store_true", help="leave the stack and its data running")
    parser.add_argument("--down", action="store_true", help="remove a kept stack and exit")
    parser.add_argument("--skip-unit-tests", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=2.0, help="refuse to start below this (2)")
    args = parser.parse_args()

    if not shutil.which("docker") or run(["docker", "info"]).returncode:
        print("Docker is not running. Start Docker Desktop and try again.")
        return 2
    lock = lock_or_none()
    if lock is None:
        print("Another run of this test is in progress. Wait for it to finish.")
        return 2
    if args.down:
        remove_stack()
        remove_work_dirs()
        print("Removed the test stack.")
        return 0
    if leftovers():
        print("A test stack from an earlier run exists. Remove it first:\n"
              "    python3 scripts/container_test/run.py --down")
        return 2
    if not port_is_free(args.port):
        print(f"Port {args.port} is in use. Choose another with --port.")
        return 2
    free = shutil.disk_usage(REPO).free / 1e9
    if free < args.min_free_gb:
        print(f"Only {free:.1f} GB free; the build needs about {args.min_free_gb:g} GB.")
        return 2

    work = Path(tempfile.mkdtemp(prefix=WORK_PREFIX)).resolve()
    stack = Stack(work, args.port)
    stack.kb.mkdir()
    started = False
    try:
        copy_tree(stack.src)
        print("Building and starting the test stack...", flush=True)
        require(stack.compose("build", "neuralforge"), "build")
        require(stack.compose("up", "-d"), "start")
        if not stack.wait_up():
            raise RuntimeError("the app did not start:\n" + stack.compose("logs", "neuralforge").stdout[-2000:])
        started = True
        for step in (check_access, check_content, check_files, check_chat,
                     check_large_document, check_operations):
            step(stack)
        if not args.skip_unit_tests:
            check_unit_tests(stack)
    finally:
        if args.keep:
            state = f"Left running at {stack.base}" if started else "Did not start; left for inspection"
            print(f"{state} (files in {work}). "
                  "Remove with: python3 scripts/container_test/run.py --down")
        else:
            try:
                remove_stack()
            finally:
                shutil.rmtree(work, ignore_errors=True)

    failed = len(RESULTS) - sum(RESULTS)
    print(f"\n{sum(RESULTS)} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
