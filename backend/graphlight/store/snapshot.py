"""The whole graph in memory, loaded from one JSON file."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..models import GraphData
from .base import GraphStore


class _Index:
    def __init__(self, vectors: dict[str, list[float]]):
        self.ids = sorted(vectors)
        self.row = {key: i for i, key in enumerate(self.ids)}
        self.matrix = np.array([vectors[k] for k in self.ids], dtype=np.float32)

    def top(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = self.matrix @ np.asarray(vector, dtype=np.float32)
        best = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in best]


class SnapshotStore(GraphStore):
    """Read-only when serving; `save` swaps the in-memory graph and, if set, the file."""

    def __init__(self, data: GraphData | None = None, path: Path | None = None):
        self.path = path
        self._load(data or GraphData())

    @classmethod
    def from_file(cls, path: Path) -> SnapshotStore:
        data = GraphData.model_validate_json(path.read_text()) if path.exists() else GraphData()
        return cls(data, path)

    def _load(self, data: GraphData) -> None:
        self._data = data
        self._documents = {d.id: d for d in data.documents}
        self._chunks = {c.id: c for c in data.chunks}
        self._entities = {e.id: e for e in data.entities}
        self._relations = {r.id: r for r in data.relations}
        self._adjacent = defaultdict(list)
        for r in sorted(data.relations, key=lambda r: r.id):
            self._adjacent[r.source].append(r)
            self._adjacent[r.target].append(r)
        self._chunk_index = _Index(data.chunk_vectors)
        self._entity_index = _Index(data.entity_vectors)
        self._relation_index = _Index(data.relation_vectors)

    def document(self, doc_id):
        return self._documents[doc_id]

    def chunks(self, ids):
        return {i: self._chunks[i] for i in ids if i in self._chunks}

    def entities(self, ids=None):
        if ids is None:
            return dict(self._entities)
        return {i: self._entities[i] for i in ids if i in self._entities}

    def relations(self, ids):
        return {i: self._relations[i] for i in ids if i in self._relations}

    def edges_of(self, entity_ids):
        found = {r.id: r for e in entity_ids for r in self._adjacent.get(e, [])}
        return [found[k] for k in sorted(found)]

    def search_chunks(self, vector, k):
        return self._chunk_index.top(vector, k)

    def search_entities(self, vector, k):
        return self._entity_index.top(vector, k)

    def relation_scores(self, vector, ids):
        index = self._relation_index
        rows = [index.row[i] for i in ids if i in index.row]
        if not rows:
            return {}
        scores = index.matrix[rows] @ np.asarray(vector, dtype=np.float32)
        return {index.ids[row]: float(s) for row, s in zip(rows, scores)}

    def export(self):
        return self._data

    def save(self, data):
        self._load(data)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(data.model_dump_json())
