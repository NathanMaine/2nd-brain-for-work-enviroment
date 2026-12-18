"""Stand-in OpenAI-compatible model server for the container test (stdlib only)."""
import hashlib
import json
import math
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 2560
_rng = random.Random(0)
NOISE = [_rng.uniform(-1e-3, 1e-3) for _ in range(DIM)]
STATS = {"embedded": 0, "chats": 0}
LAST_CHAT = {}


def embed(text: str) -> list[float]:
    """Bag of words hashed into DIM buckets, so similar texts score high."""
    vec = NOISE[:]
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def answer(prompt: str) -> str:
    if "launch date is March" in prompt and "launch date is June" in prompt:
        return json.dumps({"conflict": True, "confidence": 0.95, "subject": "launch date",
                           "claim_1": "March", "claim_2": "June", "explanation": "dates differ"})
    if '"conflict"' in prompt:
        return json.dumps({"conflict": False})
    return "stub answer"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, kind: str = "application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/_stats":
            body = {**STATS, "last_chat": LAST_CHAT}
        else:
            body = {"object": "list", "data": [{"id": "stub"}]}
        self._send(json.dumps(body).encode())

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path.endswith("/embeddings"):
            inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
            STATS["embedded"] += len(inputs)
            data = [{"index": i, "embedding": embed(t)} for i, t in enumerate(inputs)]
            return self._send(json.dumps({"data": data}).encode())
        STATS["chats"] += 1
        prompt = "\n".join(str(m.get("content")) for m in req.get("messages", []))
        LAST_CHAT["prompt"] = prompt
        text = answer(prompt)
        if req.get("stream"):
            chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
            return self._send(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                              "text/event-stream")
        self._send(json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text}}]}).encode())


ThreadingHTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
