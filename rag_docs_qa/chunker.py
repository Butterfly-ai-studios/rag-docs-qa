"""Split text into overlapping chunks.

Why overlap? A sentence that answers a question can sit right on a chunk
boundary. Overlapping windows make sure it appears whole in at least one
chunk, at the cost of storing a little extra text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    source: str      # file the text came from
    index: int       # position of the chunk inside that file
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.index}"


def chunk_text(source: str, text: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split on paragraph boundaries first, then hard-split long paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= size:
            pieces.append(para)
        else:  # long paragraph: slide a window over it
            step = max(1, size - overlap)
            for start in range(0, len(para), step):
                pieces.append(para[start:start + size])
                if start + size >= len(para):
                    break
    # Merge small neighbouring pieces up to `size` so chunks stay meaningful.
    merged: list[str] = []
    buffer = ""
    for piece in pieces:
        if buffer and len(buffer) + len(piece) + 1 > size:
            merged.append(buffer)
            buffer = piece
        else:
            buffer = f"{buffer}\n{piece}" if buffer else piece
    if buffer:
        merged.append(buffer)
    return [Chunk(source=source, index=i, text=t) for i, t in enumerate(merged)]
