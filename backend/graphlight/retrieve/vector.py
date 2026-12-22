"""The baseline: the k passages closest to the question."""

from __future__ import annotations

from ..models import Evidence
from ..store.base import GraphStore


def vector_evidence(store: GraphStore, vector: list[float], k: int) -> list[Evidence]:
    hits = store.search_chunks(vector, k)
    chunks = store.chunks([i for i, _ in hits])
    return [
        Evidence(
            id="", kind="chunk", chunk_id=i, doc_id=chunks[i].doc_id,
            doc_title=store.document(chunks[i].doc_id).title, text=chunks[i].text, score=score,
        )
        for i, score in hits
    ]
