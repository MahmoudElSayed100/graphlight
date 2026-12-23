"""The data that flows through every stage."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "PERSON", "ORGANIZATION", "PLACE", "WORK", "MACHINE", "CONCEPT", "AWARD", "EVENT"
]
RelationType = Literal[
    "BORN_IN", "STUDIED_AT", "WORKED_AT", "MEMBER_OF", "FOUNDED", "INVENTED", "DEVELOPED",
    "WROTE", "PROPOSED", "PROGRAMMED", "COLLABORATED_WITH", "STUDENT_OF", "INFLUENCED",
    "RECEIVED_AWARD", "PART_OF", "NAMED_AFTER", "RELATED_TO",
]
Mode = Literal["vector", "graph", "hybrid"]


class Document(BaseModel):
    id: str
    title: str
    source_url: str = ""
    revision_id: str = ""
    license: str = ""


class Chunk(BaseModel):
    id: str
    doc_id: str
    index: int
    text: str


class Entity(BaseModel):
    id: str
    name: str
    type: EntityType
    aliases: list[str] = Field(default_factory=list)


class Relation(BaseModel):
    """One edge. `quote` is a verbatim substring of the chunk `chunk_id`."""

    id: str
    source: str
    target: str
    type: RelationType
    chunk_id: str
    quote: str


class MergeRecord(BaseModel):
    kept: str
    merged: str
    reason: Literal["normalised", "surname_in_document", "initials", "embedding", "llm"]
    similarity: float | None = None


class GraphData(BaseModel):
    documents: list[Document] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    merges: list[MergeRecord] = Field(default_factory=list)
    chunk_vectors: dict[str, list[float]] = Field(default_factory=dict)
    entity_vectors: dict[str, list[float]] = Field(default_factory=dict)
    relation_vectors: dict[str, list[float]] = Field(default_factory=dict)
    embedding_model: str = ""
    provenance: Literal["extracted", "scripted"] = "extracted"  # scripted: written by hand


class Evidence(BaseModel):
    """One citable item. Triples carry the sentence that supports them."""

    id: str
    kind: Literal["chunk", "relation"]
    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    relation_id: str | None = None
    triple: tuple[str, str, str] | None = None
    score: float = 0.0


class PathHop(BaseModel):
    relation_id: str
    from_id: str
    to_id: str


class GraphPath(BaseModel):
    hops: list[PathHop]
    score: float


class RetrievalResult(BaseModel):
    """What every retrieval mode returns."""

    mode: Mode
    question: str
    evidence: list[Evidence]
    paths: list[GraphPath] = Field(default_factory=list)
    linked_entities: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class Claim(BaseModel):
    text: str
    citations: list[str]


class Usage(BaseModel):
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class Answer(BaseModel):
    answerable: bool
    claims: list[Claim] = Field(default_factory=list)
    dropped_claims: list[Claim] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)

    @property
    def text(self) -> str:
        if not self.answerable:
            return NOT_FOUND
        return " ".join(c.text for c in self.claims)


NOT_FOUND = "Not in these documents."


class AskResult(BaseModel):
    retrieval: RetrievalResult
    answer: Answer | None  # None where the demo has no scripted answer (vector mode)
