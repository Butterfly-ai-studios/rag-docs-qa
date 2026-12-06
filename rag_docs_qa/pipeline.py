"""The RAG pipeline: ingest documents, then answer questions from them."""
from __future__ import annotations

import os

from .chunker import chunk_text
from .embedders import default_embedder
from .llm import default_llm
from .store import default_store


class RagPipeline:
    def __init__(self, index_path: str = "index.json"):
        self.embedder = default_embedder()
        self.store = default_store(index_path)
        self.llm = default_llm()

    def ingest_file(self, path: str) -> int:
        text = open(path, encoding="utf-8").read()
        chunks = chunk_text(os.path.basename(path), text)
        vectors = [self.embedder.embed(c.text) for c in chunks]
        self.store.add(chunks, vectors)
        return len(chunks)

    def ask(self, question: str, k: int = 4) -> dict:
        query_vec = self.embedder.embed(question)
        hits = self.store.search(query_vec, k=k)
        chunks = [chunk for chunk, _ in hits]
        return {
            "answer": self.llm.answer(question, chunks),
            "sources": [c.citation for c in chunks],
            "scores": [round(score, 3) for _, score in hits],
        }
