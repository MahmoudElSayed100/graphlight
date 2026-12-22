"""Split text into passages with IDs that do not change between runs."""

from __future__ import annotations

import hashlib
import re

from ..models import Chunk

TARGET_CHARS = 1400


def stable_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]


def sentences(paragraph: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", paragraph.strip()) if s]


def chunk_text(doc_id: str, text: str, target: int = TARGET_CHARS) -> list[Chunk]:
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n|\n(?==)", text):
        for sentence in sentences(paragraph):
            while len(sentence) > target * 2:  # no punctuation: cut on a space
                cut = sentence.rfind(" ", 0, target)
                cut = cut if cut > 0 else target
                pieces.append(sentence[:cut])
                sentence = sentence[cut:].lstrip()
            if current and len(current) + len(sentence) + 1 > target:
                pieces.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [
        Chunk(id=stable_id(doc_id, str(i), piece), doc_id=doc_id, index=i, text=piece)
        for i, piece in enumerate(pieces)
    ]
