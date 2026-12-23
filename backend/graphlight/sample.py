"""Build the SAMPLE graph and replays: hand-written, checked against the real article text.

Nothing here calls a model that writes text. The articles, the chunking, the embeddings and the
retrieval are real; the entities, relations and answers are typed by hand in corpus/sample/.
"""

from __future__ import annotations

import json

import yaml

from . import corpus
from .config import ROOT, Settings
from .embed import Embedder
from .ingest.chunk import chunk_text, stable_id
from .ingest.extract import locate_quote
from .ingest.pipeline import embed_graph
from .models import Answer, AskResult, Claim, Entity, GraphData, Relation
from .retrieve import retrieve
from .store import SnapshotStore


class SampleError(ValueError):
    pass


def sample_graph(embedder: Embedder) -> GraphData:
    documents = corpus.load(ROOT / "corpus" / "pages")
    manifest = json.loads((ROOT / "corpus" / "pages" / "manifest.json").read_text())
    by_file = {m["file"].removesuffix(".txt"): d.id for m, (d, _) in zip(manifest, documents)}
    chunks = [c for doc, text in documents for c in chunk_text(doc.id, text)]

    spec = yaml.safe_load((ROOT / "corpus" / "sample" / "graph.yaml").read_text())
    entities = {
        name: Entity(id=stable_id(name.lower(), kind), name=name, type=kind)
        for kind, names in spec["entities"].items()
        for name in names
    }
    relations = []
    for source, kind, target, file, sentence in spec["relations"]:
        for chunk in (c for c in chunks if c.doc_id == by_file[file]):
            if quote := locate_quote(sentence, chunk.text):
                break
        else:
            raise SampleError(f"quote not found in {file}: {sentence}")
        a, b = entities[source].id, entities[target].id
        relations.append(Relation(
            id=stable_id(a, kind, b), source=a, target=b, type=kind,
            chunk_id=chunk.id, quote=quote,
        ))
    used = {r.source for r in relations} | {r.target for r in relations}
    data = GraphData(
        documents=[d for d, _ in documents], chunks=chunks,
        entities=[e for e in entities.values() if e.id in used], relations=relations,
        embedding_model=embedder.name, provenance="sample",
    )
    embed_graph(data, embedder)
    return data


def sample_replays(data: GraphData, embedder: Embedder) -> dict:
    """Run real retrieval for each question and attach the hand-written answer."""
    store = SnapshotStore(data)
    ids = {e.name: e.id for e in data.entities}
    spec = yaml.safe_load((ROOT / "corpus" / "sample" / "replays.yaml").read_text())
    questions = []
    for number, item in enumerate(spec, start=1):
        results = {}
        for mode in ("graph", "hybrid", "vector"):
            found = retrieve(store, embedder, item["question"], mode)
            found.latency_ms = 0  # timing on the build machine would mean nothing to a reader
            answer = None
            if mode != "vector":
                by_pair = {
                    frozenset((r.source, r.target)): e.id
                    for e in found.evidence if e.relation_id
                    for r in [store.relations([e.relation_id])[e.relation_id]]
                }
                claims = []
                for text, pairs in item["claims"]:
                    keys = [frozenset((ids[a], ids[b])) for a, b in pairs]
                    missing = [p for p, k in zip(pairs, keys) if k not in by_pair]
                    if missing:
                        raise SampleError(f"{mode}, {item['question']!r}: not retrieved {missing}")
                    claims.append(Claim(text=text, citations=[by_pair[k] for k in keys]))
                answer = Answer(answerable=bool(claims), claims=claims)
            results[mode] = AskResult(retrieval=found, answer=answer).model_dump(
                exclude={"answer": {"usage", "dropped_claims"}}
            )
        questions.append({"id": f"q{number}", "question": item["question"], "results": results})
    return {"kind": "sample", "questions": questions}


def build(settings: Settings, embedder: Embedder) -> None:
    data = sample_graph(embedder)
    replays = sample_replays(data, embedder)
    SnapshotStore(path=settings.snapshot_path).save(data)
    (settings.data_dir / "replays.json").write_text(
        json.dumps(replays, ensure_ascii=False, indent=1) + "\n"
    )
    print(
        f"sample graph: {len(data.entities)} entities, {len(data.relations)} relations, "
        f"{len(replays['questions'])} replays, from {len(data.documents)} articles"
    )
