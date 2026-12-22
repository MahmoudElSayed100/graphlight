"""One interface, two implementations: Neo4j (live) and a JSON snapshot (demo and tests)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Chunk, Document, Entity, GraphData, Relation


class GraphStore(ABC):
    @abstractmethod
    def document(self, doc_id: str) -> Document: ...

    @abstractmethod
    def chunks(self, ids: list[str]) -> dict[str, Chunk]: ...

    @abstractmethod
    def entities(self, ids: list[str] | None = None) -> dict[str, Entity]:
        """All entities when `ids` is None."""

    @abstractmethod
    def relations(self, ids: list[str]) -> dict[str, Relation]: ...

    @abstractmethod
    def edges_of(self, entity_ids: list[str]) -> list[Relation]:
        """Every relation that starts or ends at one of these entities, sorted by id."""

    @abstractmethod
    def search_chunks(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """(chunk id, cosine similarity), best first."""

    @abstractmethod
    def search_entities(self, vector: list[float], k: int) -> list[tuple[str, float]]: ...

    @abstractmethod
    def relation_scores(self, vector: list[float], ids: list[str]) -> dict[str, float]:
        """Cosine similarity between the vector and each relation's evidence."""

    @abstractmethod
    def export(self) -> GraphData: ...

    @abstractmethod
    def save(self, data: GraphData) -> None:
        """Replace the whole graph."""

    def close(self) -> None:
        pass
