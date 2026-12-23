"""The committed sample data must stay labelled and every quote must be real."""

import json

from graphlight.config import ROOT
from graphlight.embed import HashEmbedder
from graphlight.models import GraphData
from graphlight.sample import sample_graph


def test_sample_quotes_are_verbatim_article_text():
    data = sample_graph(HashEmbedder())  # raises if a hand-typed quote is not in its article
    chunks = {c.id: c.text for c in data.chunks}
    assert data.provenance == "sample" and len(data.relations) > 40
    assert all(r.quote in chunks[r.chunk_id] for r in data.relations)


def test_committed_sample_is_labelled_and_cites_real_evidence():
    data = GraphData.model_validate_json((ROOT / "data" / "snapshot.json").read_text())
    replays = json.loads((ROOT / "data" / "replays.json").read_text())
    if data.provenance != "sample":
        return  # replaced by a real extraction run
    assert replays["kind"] == "sample" and "recorded" not in json.dumps(replays).lower()
    for question in replays["questions"]:
        assert question["results"]["vector"]["answer"] is None  # nobody hand-writes the baseline
        graph = question["results"]["graph"]
        ids = {e["id"] for e in graph["retrieval"]["evidence"]}
        assert all(set(c["citations"]) <= ids for c in graph["answer"]["claims"])
