"""Chat model clients.

``ExtractiveLLM`` is the offline fallback: it builds the answer only from
the retrieved chunks (never from outside knowledge) and cites them. It is
deliberately simple - its job is to prove the retrieval pipeline works
without an API key.

``OpenAILLM`` calls any OpenAI-compatible chat endpoint with the retrieved
chunks in the prompt and an instruction to answer only from them.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .chunker import Chunk

SYSTEM = (
    "Answer the question using ONLY the context below. "
    "If the context does not contain the answer, say you do not know. "
    "Cite the chunks you used like [source#n]."
)


class ExtractiveLLM:
    name = "extractive-offline"

    def answer(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "I do not know - no documents matched the question."
        q_words = set(re.findall(r"[a-z0-9]+", question.lower()))
        best: list[tuple[int, str, Chunk]] = []
        for chunk in chunks:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                best.append((len(q_words & words), sentence.strip(), chunk))
        best.sort(key=lambda item: item[0], reverse=True)
        picked = [b for b in best if b[0] > 0][:2] or best[:1]
        lines = [f"{sentence} [{chunk.citation}]" for _, sentence, chunk in picked if sentence]
        return " ".join(lines) if lines else "I do not know."


class OpenAILLM:
    name = "openai-compatible"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("CHAT_MODEL", "gpt-4o-mini")
        self.base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ["LLM_API_KEY"]

    def answer(self, question: str, chunks: list[Chunk]) -> str:
        context = "\n\n".join(f"[{c.citation}] {c.text}" for c in chunks)
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            "temperature": 0.1,
        }).encode()
        req = urllib.request.Request(
            f"{self.base}/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()


def default_llm():
    return OpenAILLM() if os.environ.get("LLM_API_KEY") else ExtractiveLLM()
