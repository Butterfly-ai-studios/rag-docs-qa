"""Vector stores.

``MemoryVectorStore`` keeps vectors in a JSON file and scores them with
cosine similarity in pure Python. That is plenty for thousands of chunks
and keeps this project dependency-free.

``PgVectorStore`` is the production-shaped option: same interface, backed
by Postgres + pgvector when ``DATABASE_URL`` is set and psycopg is
installed. In Foundqio this is exactly the split we run: managed Postgres
with a ``tenant_id`` filter on every query.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict

from .chunker import Chunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class MemoryVectorStore:
    def __init__(self, path: str = "index.json"):
        self.path = path
        self.rows: list[dict] = []
        if os.path.exists(path):
            self.rows = json.loads(open(path).read())

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for chunk, vec in zip(chunks, vectors):
            row = asdict(chunk)
            row["vector"] = vec
            self.rows.append(row)
        with open(self.path, "w") as fh:
            json.dump(self.rows, fh)

    def search(self, query_vec: list[float], k: int = 4) -> list[tuple[Chunk, float]]:
        scored = [(Chunk(r["source"], r["index"], r["text"]), _cosine(query_vec, r["vector"]))
                  for r in self.rows]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class PgVectorStore:  # pragma: no cover - needs a live Postgres
    def __init__(self, dsn: str):
        import psycopg  # optional dependency, only for this store
        self.conn = psycopg.connect(dsn)
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS chunks ("
                "source text, idx int, text text, embedding vector)")
        self.conn.commit()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks VALUES (%s, %s, %s, %s)",
                [(c.source, c.index, c.text, v) for c, v in zip(chunks, vectors)])
        self.conn.commit()

    def search(self, query_vec: list[float], k: int = 4) -> list[tuple[Chunk, float]]:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT source, idx, text, 1 - (embedding <=> %s::vector) AS score "
                "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                (query_vec, query_vec, k))
            return [(Chunk(s, i, t), float(score)) for s, i, t, score in cur.fetchall()]


def default_store(path: str = "index.json"):
    dsn = os.environ.get("DATABASE_URL")
    return PgVectorStore(dsn) if dsn else MemoryVectorStore(path)
