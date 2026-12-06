"""Text embedders.

Two implementations behind one interface:

* ``HashingEmbedder`` - fully local, no API key, deterministic. It hashes
  word n-grams into a fixed-size vector. Quality is modest, but it makes the
  demo and the tests run anywhere, for free.
* ``OpenAIEmbedder`` - calls any OpenAI-compatible embeddings endpoint when
  ``LLM_API_KEY`` is set. This is the one you would use in production.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request

DIM = 256


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    name = "hashing-local"

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = words + [" ".join(words[i:i + 2]) for i in range(len(words) - 1)]
        for gram in grams:
            digest = hashlib.md5(gram.encode()).digest()
            idx = int.from_bytes(digest[:2], "little") % DIM
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        return _normalise(vec)


class OpenAIEmbedder:
    name = "openai-compatible"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("EMBED_MODEL", "text-embedding-3-small")
        self.base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ["LLM_API_KEY"]

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model, "input": text}).encode()
        req = urllib.request.Request(
            f"{self.base}/embeddings", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        return data["data"][0]["embedding"]


def default_embedder():
    """Real embeddings when a key exists, local hashing otherwise."""
    return OpenAIEmbedder() if os.environ.get("LLM_API_KEY") else HashingEmbedder()
