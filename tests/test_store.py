import pytest
from graphlight.retrieve import retrieve
from graphlight.retrieve.graph import connect, walk

from .conftest import EDGES, small_graph


def test_reads(store):
    assert store.document("d1").title == "History"
    assert store.chunks(["c0", "missing"])["c0"].text == EDGES[0][4]
    assert len(store.entities()) == 8
    assert store.entities(["ada"])["ada"].name == "Ada Lovelace"
    assert store.relations(["r2"])["r2"].type == "INVENTED"
    assert [r.id for r in store.edges_of(["babbage"])] == ["r1", "r2"]
    assert store.edges_of([]) == []


def test_vector_search_finds_itself(store):
    data = small_graph()
    best_id, score = store.search_chunks(data.chunk_vectors["c3"], 2)[0]
    assert best_id == "c3" and score == pytest.approx(1.0, abs=0.01)
    assert store.search_entities(data.entity_vectors["kay"], 1)[0][0] == "kay"
    scores = store.relation_scores(data.relation_vectors["r5"], ["r5", "r6"])
    assert scores["r5"] == pytest.approx(1.0, abs=0.01) and scores["r6"] < scores["r5"]


def test_export_round_trip(store):
    data = store.export()
    assert {r.id for r in data.relations} == {e[0] for e in EDGES}
    assert set(data.relation_vectors) == {e[0] for e in EDGES}


def test_shortest_path(store):
    paths = connect(store, "ada", "turing")
    assert [[h.relation_id for h in p] for p in paths] == [["r1", "r2", "r3"]]
    assert [h.to_id for h in paths[0]] == ["babbage", "engine", "turing"]
    assert connect(store, "ada", "island") == []
    assert connect(store, "ada", "kay") == []  # five hops apart, beyond the limit


def test_walk_is_bounded_and_simple(store, embedder):
    vector = [float(x) for x in embedder.embed(["engine"])[0]]
    for path in walk(store, "ada", vector):
        nodes = ["ada", *(h.to_id for h in path)]
        assert len(path) <= 3 and len(set(nodes)) == len(nodes)


def test_graph_mode_returns_the_path_with_evidence(store, embedder):
    result = retrieve(store, embedder, "How is Ada Lovelace connected to Alan Turing?", "graph")
    assert {"ada", "turing"} <= set(result.linked_entities)
    assert [h.relation_id for h in result.paths[0].hops] == ["r1", "r2", "r3"]
    assert [e.id for e in result.evidence] == [f"E{i + 1}" for i in range(len(result.evidence))]
    for item in result.evidence:
        assert item.text in store.chunks([item.chunk_id])[item.chunk_id].text


@pytest.mark.parametrize("mode", ["vector", "graph", "hybrid"])
def test_every_mode_returns_the_same_type(store, embedder, mode):
    result = retrieve(store, embedder, "Who received the Turing Award?", mode)
    assert result.mode == mode and result.evidence


def test_provenance_survives_a_round_trip(store):
    data = store.export()
    data.provenance = "scripted"
    store.save(data)
    assert store.export().provenance == "scripted"
