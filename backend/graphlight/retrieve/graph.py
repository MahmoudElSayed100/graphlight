"""Link the question to entities, walk up to three hops, rank the paths."""

from __future__ import annotations

from itertools import combinations

from ..embed import Embedder
from ..models import Evidence, GraphPath, PathHop, Relation
from ..resolve import normalise
from ..store.base import GraphStore

MAX_HOPS = 3
MAX_LINKED = 5
BEAM = 30          # edges kept per expansion step
HUB_LIMIT = 200    # do not walk *through* entities with more edges than this
MAX_PATHS = 6
MAX_EVIDENCE = 14
HOP_PENALTY = 0.03
HUB_PENALTY = 0.01


def link_entities(store: GraphStore, question: str, vector: list[float]) -> list[str]:
    """Names (or surnames) written in the question first, then close embeddings."""
    text = f" {normalise(question)} "
    entities = store.entities()
    named: list[tuple[int, int, str]] = []  # (match length, degree, id)
    for entity in entities.values():
        best = 0
        for name in [entity.name, *entity.aliases]:
            norm = normalise(name)
            if len(norm) > 2 and f" {norm} " in text:
                best = max(best, len(norm))
            elif entity.type == "PERSON" and len(norm.split()) > 1:
                surname = norm.split()[-1]
                if len(surname) > 3 and f" {surname} " in text:
                    best = max(best, len(surname))
        if best:
            named.append((best, len(store.edges_of([entity.id])), entity.id))
    named.sort(key=lambda t: (-t[0], -t[1], t[2]))

    linked: list[str] = []
    covered: list[str] = []
    for _, _, eid in named:
        names = {normalise(n) for n in [entities[eid].name, *entities[eid].aliases]}
        words = {w for n in names for w in n.split() if f" {w} " in text}
        if any(words <= set(c.split()) for c in covered):  # already explained by a longer match
            continue
        covered.append(" ".join(sorted(words)))
        linked.append(eid)
    if len(linked) < 2:
        for eid, score in store.search_entities(vector, 3):
            if score > 0.6 and eid not in linked:
                linked.append(eid)
    def position(eid: str) -> int:
        """Where the question first mentions the entity, so paths read in the question's order."""
        names = [entities[eid].name, *entities[eid].aliases]
        words = {w for n in names for w in normalise(n).split()}
        found = [text.find(f" {w} ") for w in words if f" {w} " in text]
        return min(found, default=len(text))

    return sorted(linked[:MAX_LINKED], key=position)


def _other(relation: Relation, node: str) -> str:
    return relation.target if relation.source == node else relation.source


def walk(store: GraphStore, start: str, vector: list[float]) -> list[list[PathHop]]:
    """All simple paths of up to MAX_HOPS from `start`, pruned to the most relevant edges."""
    frontier: list[list[PathHop]] = [[]]
    found: list[list[PathHop]] = []
    for _ in range(MAX_HOPS):
        ends = {(p[-1].to_id if p else start) for p in frontier}
        edges = store.edges_of(sorted(ends))
        adjacent: dict[str, list[Relation]] = {}
        for r in edges:
            adjacent.setdefault(r.source, []).append(r)
            adjacent.setdefault(r.target, []).append(r)
        scores = store.relation_scores(vector, [r.id for r in edges])
        extended: list[tuple[float, list[PathHop]]] = []
        for path in frontier:
            node = path[-1].to_id if path else start
            if path and len(adjacent.get(node, [])) > HUB_LIMIT:
                continue
            seen = {start, *(h.to_id for h in path)}
            for r in adjacent.get(node, []):
                nxt = _other(r, node)
                if nxt not in seen:
                    hop = PathHop(relation_id=r.id, from_id=node, to_id=nxt)
                    extended.append((scores.get(r.id, 0.0), [*path, hop]))
        extended.sort(key=lambda t: (-t[0], [h.relation_id for h in t[1]]))
        frontier = [p for _, p in extended[:BEAM]]
        found += frontier
    return found


def connect(store: GraphStore, a: str, b: str) -> list[list[PathHop]]:
    """Shortest paths from a to b of up to MAX_HOPS (breadth first, not beam limited)."""
    frontier: list[list[PathHop]] = [[]]
    for _ in range(MAX_HOPS):
        ends = {(p[-1].to_id if p else a) for p in frontier}
        adjacent: dict[str, list[Relation]] = {}
        for r in store.edges_of(sorted(ends)):
            adjacent.setdefault(r.source, []).append(r)
            adjacent.setdefault(r.target, []).append(r)
        extended = []
        for path in frontier:
            node = path[-1].to_id if path else a
            if path and len(adjacent.get(node, [])) > HUB_LIMIT:
                continue
            seen = {a, *(h.to_id for h in path)}
            for r in adjacent.get(node, []):
                nxt = _other(r, node)
                if nxt not in seen:
                    extended.append([*path, PathHop(relation_id=r.id, from_id=node, to_id=nxt)])
        hits = [p for p in extended if p[-1].to_id == b]
        if hits:
            return hits
        frontier = extended[:5000]
    return []


def graph_evidence(
    store: GraphStore, embedder: Embedder, question: str, vector: list[float]
) -> tuple[list[Evidence], list[GraphPath], list[str]]:
    linked = link_entities(store, question, vector)
    bridges = [p for a, b in combinations(linked, 2) for p in connect(store, a, b)]
    walks = [p for start in linked for p in walk(store, start, vector)]
    ids = sorted({h.relation_id for p in bridges + walks for h in p})
    scores = store.relation_scores(vector, ids)
    degree: dict[str, int] = {}

    def rank(path: list[PathHop]) -> float:
        relevance = sum(scores.get(h.relation_id, 0.0) for h in path) / len(path)
        for hop in path[:-1]:  # penalise routes through hubs
            if hop.to_id not in degree:
                degree[hop.to_id] = len(store.edges_of([hop.to_id]))
        hubs = sum(degree[h.to_id] > 25 for h in path[:-1])
        return relevance - HOP_PENALTY * (len(path) - 1) - HUB_PENALTY * hubs

    ranked_bridges = sorted(bridges, key=lambda p: (-rank(p), [h.relation_id for h in p]))
    ranked_walks = sorted(walks, key=lambda p: (-rank(p), [h.relation_id for h in p]))

    chosen: list[list[PathHop]] = []
    used: set[str] = set()
    for group, limit in ((ranked_bridges, 3), (ranked_walks, MAX_PATHS)):
        taken = 0
        for path in group:
            new = {h.relation_id for h in path} - used
            if not new or len(used | new) > MAX_EVIDENCE:
                continue
            chosen.append(path)
            used |= new
            taken += 1
            if taken == limit or len(chosen) == MAX_PATHS:
                break

    order = list(dict.fromkeys(h.relation_id for p in chosen for h in p))
    relations = store.relations(order)
    chunks = store.chunks([r.chunk_id for r in relations.values()])
    entities = store.entities(
        [x for r in relations.values() for x in (r.source, r.target)]
    )
    evidence = []
    for rid in order:
        r = relations[rid]
        doc = store.document(chunks[r.chunk_id].doc_id)
        evidence.append(Evidence(
            id="", kind="relation", chunk_id=r.chunk_id, doc_id=doc.id, doc_title=doc.title,
            text=r.quote, relation_id=rid, score=scores.get(rid, 0.0),
            triple=(entities[r.source].name, r.type, entities[r.target].name),
        ))
    paths = [GraphPath(hops=p, score=round(rank(p), 4)) for p in chosen]
    return evidence, paths, linked
