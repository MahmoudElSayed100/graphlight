"""Three ways to find evidence, one result type."""

from __future__ import annotations

import time

from ..embed import Embedder
from ..models import Mode, RetrievalResult
from ..store.base import GraphStore
from .graph import graph_evidence
from .vector import vector_evidence

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def embed_query(embedder: Embedder, question: str) -> list[float]:
    prefix = QUERY_PREFIX if "bge" in embedder.name else ""
    return [float(x) for x in embedder.embed([prefix + question])[0]]


def retrieve(store: GraphStore, embedder: Embedder, question: str, mode: Mode) -> RetrievalResult:
    started = time.perf_counter()
    vector = embed_query(embedder, question)
    paths, linked, evidence = [], [], []
    if mode in ("graph", "hybrid"):
        evidence, paths, linked = graph_evidence(store, embedder, question, vector)
    if mode == "vector":
        evidence = vector_evidence(store, vector, k=6)
    elif mode == "hybrid":
        evidence = evidence[:10] + vector_evidence(store, vector, k=3)
    # IDs are assigned last, so every mode numbers its evidence the same way.
    evidence = [e.model_copy(update={"id": f"E{i}"}) for i, e in enumerate(evidence, start=1)]
    return RetrievalResult(
        mode=mode, question=question, evidence=evidence, paths=paths, linked_entities=linked,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
