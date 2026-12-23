"""The JSON shapes the browser reads, shared by the live API and the static demo."""

from __future__ import annotations

import networkx as nx

from .models import GraphData


def layout(data: GraphData) -> dict[str, tuple[float, float]]:
    graph = nx.Graph()
    graph.add_nodes_from(e.id for e in data.entities)
    graph.add_edges_from((r.source, r.target) for r in data.relations)
    if not graph:
        return {}
    pos = nx.spring_layout(graph, seed=7, iterations=120, k=2.2 / max(len(graph), 1) ** 0.5)
    return {k: (round(float(v[0]) * 1000, 1), round(float(v[1]) * 1000, 1)) for k, v in pos.items()}


def web_graph(data: GraphData) -> dict:
    pos = layout(data)
    degree = {e.id: 0 for e in data.entities}
    for r in data.relations:
        degree[r.source] += 1
        degree[r.target] += 1
    return {
        "provenance": data.provenance,
        "documents": [d.model_dump() for d in data.documents],
        "entities": [
            {**e.model_dump(), "x": pos[e.id][0], "y": pos[e.id][1], "degree": degree[e.id]}
            for e in data.entities
        ],
        "relations": [r.model_dump() for r in data.relations],
        "chunks": {c.id: {"doc_id": c.doc_id, "text": c.text} for c in data.chunks},
    }
