"""Documents in, a graph out."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..embed import Embedder
from ..llm import LLM, LLMError, SpendCapExceeded
from ..models import Document, GraphData, Relation
from ..resolve import resolve
from .chunk import chunk_text, stable_id
from .extract import Extraction, extract_chunk

MIN_FAILURES = 5
MAX_FAILED_SHARE = 0.2


def build_graph(
    documents: list[tuple[Document, str]],
    llm: LLM,
    embedder: Embedder,
    bulk_model: str,
    merge_model: str,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[GraphData, list[dict]]:
    """Return the graph and every relation that was rejected, with the reason."""
    chunks = [c for doc, text in documents for c in chunk_text(doc.id, text)]
    failed: list[dict] = []

    def attempt(chunk):
        try:
            return extract_chunk(llm, bulk_model, chunk)
        except SpendCapExceeded:
            raise
        except LLMError as error:  # refusal, cut off at max_tokens, broken schema
            failed.append({"chunk_id": chunk.id, "reason": "passage_failed", "error": str(error)})
            if len(failed) > max(MIN_FAILURES, len(chunks) * MAX_FAILED_SHARE):
                raise LLMError(f"too many passages failed; last error: {error}") from error
            return Extraction([], [], [])

    extractions: list[Extraction] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, result in enumerate(
            pool.map(attempt, chunks), start=1
        ):
            extractions.append(result)
            if progress:
                progress(done, len(chunks))

    mentions = [m for e in extractions for m in e.mentions]
    entities, mapping, merges = resolve(mentions, embedder, llm, merge_model)

    relations: dict[str, Relation] = {}
    for raw in (r for e in extractions for r in e.relations):
        source = mapping.get((raw.doc_id, raw.source))
        target = mapping.get((raw.doc_id, raw.target))
        if not source or not target or source == target:
            continue
        rid = stable_id(source, raw.type, target)  # one edge per fact, first quote wins
        relations.setdefault(rid, Relation(
            id=rid, source=source, target=target, type=raw.type,
            chunk_id=raw.chunk_id, quote=raw.quote,
        ))

    used = {r.source for r in relations.values()} | {r.target for r in relations.values()}
    data = GraphData(
        documents=[d for d, _ in documents],
        chunks=chunks,
        entities=[e for e in entities if e.id in used],
        relations=list(relations.values()),
        merges=merges,
        embedding_model=embedder.name,
    )
    embed_graph(data, embedder)
    if chunks and len(failed) == len(chunks):
        raise LLMError(failed[0]["error"])
    return data, [r for e in extractions for r in e.rejected] + failed


def embed_graph(data: GraphData, embedder: Embedder) -> None:
    titles = {d.id: d.title for d in data.documents}
    data.chunk_vectors = _vectors(
        embedder, {c.id: f"{titles[c.doc_id]}. {c.text}" for c in data.chunks}
    )
    data.entity_vectors = _vectors(embedder, {e.id: e.name for e in data.entities})
    names = {e.id: e.name for e in data.entities}
    data.relation_vectors = _vectors(embedder, {
        r.id: f"{names[r.source]} {r.type.replace('_', ' ').lower()} {names[r.target]}. {r.quote}"
        for r in data.relations
    })


def _vectors(embedder: Embedder, texts: dict[str, str]) -> dict[str, list[float]]:
    matrix = embedder.embed(list(texts.values()))
    return {key: [round(float(x), 5) for x in row] for key, row in zip(texts, matrix)}


def merge_graphs(base: GraphData, new: GraphData, embedder: Embedder) -> GraphData:
    """Add an uploaded document's graph. Entities with the same normalised name and type join."""
    from ..resolve import normalise

    known = {(normalise(n), e.type): e.id for e in base.entities for n in [e.name, *e.aliases]}
    remap = {
        e.id: known[key]
        for e in new.entities
        if (key := (normalise(e.name), e.type)) in known
    }
    data = base.model_copy(deep=True)
    have_docs = {d.id for d in data.documents}
    if new.documents and all(d.id in have_docs for d in new.documents):
        return data
    data.documents += new.documents
    data.chunks += new.chunks
    data.entities += [e for e in new.entities if e.id not in remap]
    have = {r.id for r in data.relations}
    for r in new.relations:
        source, target = remap.get(r.source, r.source), remap.get(r.target, r.target)
        rid = stable_id(source, r.type, target)
        if rid not in have and source != target:
            have.add(rid)
            data.relations.append(
                r.model_copy(update={"id": rid, "source": source, "target": target})
            )
            data.relation_vectors[rid] = new.relation_vectors[r.id]
    data.merges += new.merges
    data.chunk_vectors.update(new.chunk_vectors)
    data.entity_vectors.update(
        {k: v for k, v in new.entity_vectors.items() if k not in remap}
    )
    return data
