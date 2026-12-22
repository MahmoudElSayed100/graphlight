import os

import pytest
from graphlight.embed import HashEmbedder
from graphlight.ingest.pipeline import embed_graph
from graphlight.models import Chunk, Document, Entity, GraphData, Relation, Usage
from graphlight.store import SnapshotStore


class FakeLLM:
    """A scripted stand-in for Claude. Used by tests only, never for anything shown as real."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def json(self, *, model, system, user, schema, max_tokens=4000):
        self.calls.append({"model": model, "system": system, "user": user})
        return self.handler(system=system, user=user, schema=schema), Usage(model=model)


ENTITIES = [
    ("ada", "Ada Lovelace", "PERSON"),
    ("babbage", "Charles Babbage", "PERSON"),
    ("engine", "Analytical Engine", "MACHINE"),
    ("turing", "Alan Turing", "PERSON"),
    ("award", "Turing Award", "AWARD"),
    ("kay", "Alan Kay", "PERSON"),
    ("island", "Unconnected Island", "PLACE"),
    ("other", "Other Island", "PLACE"),
]
EDGES = [
    ("r1", "ada", "COLLABORATED_WITH", "babbage", "Ada Lovelace worked with Charles Babbage."),
    ("r2", "babbage", "INVENTED", "engine", "Charles Babbage designed the Analytical Engine."),
    ("r3", "turing", "INFLUENCED", "engine", "Alan Turing studied the Analytical Engine."),
    ("r4", "award", "NAMED_AFTER", "turing", "The Turing Award is named after Alan Turing."),
    ("r5", "kay", "RECEIVED_AWARD", "award", "Alan Kay received the Turing Award."),
    ("r6", "island", "PART_OF", "other", "Unconnected Island is part of Other Island."),
]


def small_graph() -> GraphData:
    data = GraphData(
        documents=[Document(id="d1", title="History")],
        chunks=[
            Chunk(id=f"c{i}", doc_id="d1", index=i, text=e[4]) for i, e in enumerate(EDGES)
        ],
        entities=[Entity(id=i, name=n, type=t) for i, n, t in ENTITIES],
        relations=[
            Relation(id=rid, source=s, type=t, target=o, chunk_id=f"c{i}", quote=q)
            for i, (rid, s, t, o, q) in enumerate(EDGES)
        ],
    )
    embed_graph(data, HashEmbedder())
    data.embedding_model = HashEmbedder.name
    return data


def neo4j_params():
    return (
        os.environ.get("GRAPHLIGHT_TEST_NEO4J_URI"),
        "neo4j",
        os.environ.get("GRAPHLIGHT_NEO4J_PASSWORD", "graphlight-local"),
    )


@pytest.fixture(params=["snapshot", "neo4j"])
def store(request):
    """Every test using this fixture runs against both storage implementations."""
    if request.param == "snapshot":
        yield SnapshotStore(small_graph())
        return
    uri, user, password = neo4j_params()
    if not uri:
        pytest.skip("set GRAPHLIGHT_TEST_NEO4J_URI to run the Neo4j tests (it wipes that database)")
    from graphlight.store.neo4j_store import Neo4jStore

    neo = Neo4jStore(uri, user, password)
    neo.save(small_graph())
    yield neo
    neo.close()


@pytest.fixture
def embedder():
    return HashEmbedder()
