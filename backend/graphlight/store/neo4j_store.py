"""Neo4j 5: the graph lives as nodes and relationships, vectors in native vector indexes."""

from __future__ import annotations

from ..models import Chunk, Document, Entity, GraphData, MergeRecord, Relation
from .base import GraphStore

_REL_FIELDS = (
    "r.id AS id, a.id AS source, b.id AS target, type(r) AS type, "
    "r.chunk_id AS chunk_id, r.quote AS quote"
)


class Neo4jStore(GraphStore):
    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase

        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver.verify_connectivity()

    def close(self):
        self._driver.close()

    def _run(self, query: str, **params) -> list[dict]:
        records, _, _ = self._driver.execute_query(query, parameters_=params)
        return [r.data() for r in records]

    def document(self, doc_id):
        rows = self._run("MATCH (d:Document {id: $id}) RETURN d {.*} AS d", id=doc_id)
        return Document(**rows[0]["d"])

    def chunks(self, ids):
        rows = self._run(
            "MATCH (c:Chunk) WHERE c.id IN $ids "
            "RETURN c {.id, .doc_id, .index, .text} AS c", ids=ids,
        )
        return {r["c"]["id"]: Chunk(**r["c"]) for r in rows}

    def entities(self, ids=None):
        where = "" if ids is None else "WHERE e.id IN $ids "
        rows = self._run(
            f"MATCH (e:Entity) {where}RETURN e {{.id, .name, .type, .aliases}} AS e", ids=ids
        )
        return {r["e"]["id"]: Entity(**r["e"]) for r in rows}

    def relations(self, ids):
        rows = self._run(
            f"MATCH (a:Entity)-[r]->(b:Entity) WHERE r.id IN $ids RETURN {_REL_FIELDS}", ids=ids
        )
        return {r["id"]: Relation(**r) for r in rows}

    def edges_of(self, entity_ids):
        rows = self._run(
            "MATCH (e:Entity)-[r]-() WHERE e.id IN $ids "
            "WITH DISTINCT r, startNode(r) AS a, endNode(r) AS b "
            f"RETURN {_REL_FIELDS} ORDER BY id", ids=entity_ids,
        )
        return [Relation(**r) for r in rows]

    def _search(self, index: str, vector: list[float], k: int):
        if k <= 0:
            return []
        rows = self._run(
            "CALL db.index.vector.queryNodes($index, $k, $vector) YIELD node, score "
            "RETURN node.id AS id, score ORDER BY score DESC, id", index=index, k=k, vector=vector,
        )
        # Neo4j reports cosine as (1 + cos) / 2.
        return [(r["id"], 2 * r["score"] - 1) for r in rows]

    def search_chunks(self, vector, k):
        return self._search("chunk_vectors", vector, k)

    def search_entities(self, vector, k):
        return self._search("entity_vectors", vector, k)

    def relation_scores(self, vector, ids):
        rows = self._run(
            "MATCH ()-[r]->() WHERE r.id IN $ids "
            "RETURN r.id AS id, vector.similarity.cosine(r.vector, $vector) AS score",
            ids=ids, vector=vector,
        )
        return {r["id"]: 2 * r["score"] - 1 for r in rows}

    def save(self, data):
        self._run("MATCH (n) DETACH DELETE n")
        for index in ("chunk_vectors", "entity_vectors"):
            self._run(f"DROP INDEX {index} IF EXISTS")
        for label in ("Document", "Chunk", "Entity"):
            self._run(
                f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
            )
        self._run(
            "UNWIND $rows AS row CREATE (d:Document) SET d = row",
            rows=[d.model_dump() for d in data.documents],
        )
        self._run(
            "UNWIND $rows AS row MATCH (d:Document {id: row.doc_id}) "
            "CREATE (c:Chunk)-[:PART_OF_DOC]->(d) SET c = row",
            rows=[
                {**c.model_dump(), "vector": data.chunk_vectors[c.id]} for c in data.chunks
            ],
        )
        self._run(
            "UNWIND $rows AS row CREATE (e:Entity) SET e = row",
            rows=[
                {**e.model_dump(), "vector": data.entity_vectors[e.id]} for e in data.entities
            ],
        )
        by_type: dict[str, list[dict]] = {}
        for r in data.relations:
            by_type.setdefault(r.type, []).append(
                {**r.model_dump(), "vector": data.relation_vectors[r.id]}
            )
        for rel_type, rows in by_type.items():  # type is validated by the Relation model
            self._run(
                "UNWIND $rows AS row "
                "MATCH (a:Entity {id: row.source}), (b:Entity {id: row.target}) "
                f"CREATE (a)-[r:{rel_type}]->(b) SET r.id = row.id, r.quote = row.quote, "
                "r.chunk_id = row.chunk_id, r.vector = row.vector", rows=rows,
            )
        self._run(
            "CREATE (:Meta {embedding_model: $model, provenance: $provenance, merges: $merges})",
            model=data.embedding_model,
            provenance=data.provenance,
            merges=[m.model_dump_json() for m in data.merges],
        )
        dim = len(next(iter(data.chunk_vectors.values()), [0] * 384))
        for index, label in (("chunk_vectors", "Chunk"), ("entity_vectors", "Entity")):
            self._run(
                f"CREATE VECTOR INDEX {index} FOR (n:{label}) ON n.vector OPTIONS "
                "{indexConfig: {`vector.dimensions`: $dim, "
                "`vector.similarity_function`: 'cosine', "
                "`vector.quantization.enabled`: false}}", dim=dim,
            )
        self._run("CALL db.awaitIndexes(120)")

    def is_empty(self) -> bool:
        return not self._run("MATCH (n:Meta) RETURN n LIMIT 1")

    def export(self):
        meta = self._run("MATCH (m:Meta) RETURN m {.*} AS m")
        meta = meta[0]["m"] if meta else {}
        docs = self._run("MATCH (d:Document) RETURN d {.*} AS d ORDER BY d.id")
        chunks = self._run("MATCH (c:Chunk) RETURN c {.*} AS c ORDER BY c.doc_id, c.index")
        entities = self._run("MATCH (e:Entity) RETURN e {.*} AS e ORDER BY e.id")
        relations = self._run(
            f"MATCH (a:Entity)-[r]->(b:Entity) RETURN {_REL_FIELDS}, r.vector AS vector ORDER BY id"
        )
        return GraphData(
            documents=[Document(**r["d"]) for r in docs],
            chunks=[Chunk(**{k: v for k, v in r["c"].items() if k != "vector"}) for r in chunks],
            entities=[
                Entity(**{k: v for k, v in r["e"].items() if k != "vector"}) for r in entities
            ],
            relations=[
                Relation(**{k: v for k, v in r.items() if k != "vector"}) for r in relations
            ],
            chunk_vectors={r["c"]["id"]: r["c"]["vector"] for r in chunks},
            entity_vectors={r["e"]["id"]: r["e"]["vector"] for r in entities},
            relation_vectors={r["id"]: r["vector"] for r in relations},
            merges=[MergeRecord.model_validate_json(m) for m in meta.get("merges", [])],
            embedding_model=meta.get("embedding_model", ""),
            provenance=meta.get("provenance", "extracted"),
        )
