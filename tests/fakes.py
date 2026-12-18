"""In-memory stand-ins for Qdrant and the embedding server.

Lets ingestion -> retrieval -> analysis run end to end in tests with the
real pipeline code, no network and no models.
"""
import hashlib
import math
import re

from forge.core import embeddings, qdrant_client

DIM = 64


def fake_vector(text: str) -> list[float]:
    """Deterministic bag-of-words vector (L2-normalized) ignoring the query instruction."""
    if "Query:" in text:
        text = text.split("Query:", 1)[1]
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) < 3:
            continue
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeQdrant:
    def __init__(self):
        self.points: dict[str, dict] = {}

    # --- API mirrored from forge.core.qdrant_client ---
    def upsert_points(self, points):
        for p in points:
            self.points[p["id"]] = p
        return len(points)

    def delete_by_document(self, document_id):
        for pid in [k for k, p in self.points.items() if p["payload"].get("document_id") == document_id]:
            del self.points[pid]
        return True

    def get_document_chunks(self, document_id):
        out = [
            {"id": pid, "text": p["payload"]["text"], "vector": p["vector"], "payload": p["payload"]}
            for pid, p in self.points.items() if p["payload"].get("document_id") == document_id
        ]
        return sorted(out, key=lambda c: c["payload"].get("chunk_index", 0))

    def search_vectors(self, vector, limit=10, expert=None, must_filters=None, should_filters=None):
        hits = []
        for pid, p in self.points.items():
            pl = p["payload"]
            if expert and pl.get("creator") != expert:
                continue
            score = sum(a * b for a, b in zip(vector, p["vector"]))
            hits.append({
                "score": score, "expert": pl.get("creator", ""), "title": pl.get("title", ""),
                "text": pl.get("text", ""), "source": pl.get("source", ""),
                "chunk_index": pl.get("chunk_index", 0), "id": pid,
                "document_id": pl.get("document_id"), "source_type": pl.get("source_type", ""),
                "entity_type": pl.get("entity_type", ""), "modified_at": pl.get("modified_at"),
                "ingested_at": pl.get("ingested_at"),
            })
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:limit]

    def get_all_expert_names(self):
        return sorted({p["payload"].get("creator") for p in self.points.values() if p["payload"].get("creator")})

    def install(self, monkeypatch):
        for name in ("upsert_points", "delete_by_document", "get_document_chunks",
                     "search_vectors", "get_all_expert_names"):
            monkeypatch.setattr(qdrant_client, name, getattr(self, name))

        async def _embed(texts):
            return [fake_vector(t) for t in texts]
        monkeypatch.setattr(embeddings, "infer_embedding", _embed)
        embeddings.clear_cache()
        return self
