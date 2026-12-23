"""`graphlight <command>`"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import yaml

from . import corpus
from .config import ROOT, Settings
from .embed import make_embedder
from .ingest.chunk import chunk_text
from .llm import ClaudeLLM, LLMError, SpendCapExceeded, cost_of
from .models import GraphData
from .service import MODES, ask
from .store import SnapshotStore, open_store
from .web import web_graph


def _llm(settings: Settings) -> ClaudeLLM:
    cache = settings.data_dir / "raw" / "llm_calls.jsonl"
    return ClaudeLLM(cache, settings.spend_cap_usd, settings.ledger_path)


def _confirm_cost(estimate: float, settings: Settings, yes: bool) -> None:
    print(f"Estimated cost: about ${estimate:.2f} (cap ${settings.spend_cap_usd:.2f})")
    if estimate > settings.spend_cap_usd:
        sys.exit("The estimate is above the cap. Raise GRAPHLIGHT_SPEND_CAP_USD to continue.")
    if not yes and input("Continue? [y/N] ").strip().lower() != "y":
        sys.exit("Stopped.")


def _require_extracted(store) -> None:
    """Numbers and recordings only mean something on a graph the pipeline built."""
    if store.export().provenance == "scripted":
        sys.exit("This is the hand-written demo graph. Run `graphlight ingest` first.")


def cmd_fetch(args, settings):
    config = yaml.safe_load((ROOT / "corpus" / "articles.yaml").read_text())
    corpus.fetch(config["titles"], ROOT / "corpus" / "pages", config["max_chars_per_article"])


def cmd_ingest(args, settings):
    from .ingest.pipeline import build_graph

    documents = corpus.load(ROOT / "corpus" / "pages")
    chunks = [c for d, t in documents for c in chunk_text(d.id, t)]
    # About 4 characters per token; the schema and instructions add ~900 input tokens a call.
    tokens_in = sum(len(c.text) // 4 + 900 for c in chunks)
    estimate = cost_of(settings.bulk_model, tokens_in, 900 * len(chunks))
    estimate += cost_of(settings.reasoning_model, 400 * 300, 100 * 300)  # merge questions
    print(f"{len(documents)} documents, {len(chunks)} chunks")
    _confirm_cost(estimate, settings, args.yes)
    llm = _llm(settings)

    def progress(done, total):
        if done % 50 == 0 or done == total:
            print(f"  extracted {done}/{total} (spent ${llm.spent_usd:.2f})", flush=True)

    data, rejected = build_graph(
        documents, llm, make_embedder(settings.embedding_model),
        settings.bulk_model, settings.reasoning_model, progress=progress,
    )
    SnapshotStore(path=settings.snapshot_path).save(data)
    (settings.data_dir / "replays.json").unlink(missing_ok=True)  # they belong to the old graph
    raw = settings.data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "rejected_relations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected)
    )
    (raw / "merges.jsonl").write_text(
        "".join(m.model_dump_json() + "\n" for m in data.merges)
    )
    stats = {
        "date": date.today().isoformat(), "bulk_model": settings.bulk_model,
        "reasoning_model": settings.reasoning_model, "embedding_model": data.embedding_model,
        "documents": len(data.documents), "chunks": len(data.chunks),
        "entities": len(data.entities), "relations": len(data.relations),
        "rejected_relations": sum(r["reason"] != "passage_failed" for r in rejected),
        "failed_passages": sum(r["reason"] == "passage_failed" for r in rejected),
        "merges": len(data.merges),
        "cost_usd": round(llm.spent_usd, 4),
    }
    (raw / "ingest_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def cmd_build_demo(args, settings):
    from .demo import build

    build(settings, make_embedder(settings.embedding_model))


def cmd_eval_retrieval(args, settings):
    from .evaluate import run_retrieval

    run_retrieval(settings)


def cmd_load_neo4j(args, settings):
    from .store.neo4j_store import Neo4jStore

    data = GraphData.model_validate_json(settings.snapshot_path.read_text())
    store = Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    if args.if_empty and not store.is_empty():
        print("Neo4j already holds a graph; leaving it. Drop --if-empty to replace it.")
        return
    store.save(data)
    store.close()
    print(f"Loaded {len(data.entities)} entities and {len(data.relations)} relations into Neo4j")


def cmd_ask(args, settings):
    result = ask(
        open_store(settings), make_embedder(settings.embedding_model), _llm(settings),
        settings, args.question, args.mode,
    )
    print(result.answer.text)
    for e in result.retrieval.evidence:
        print(f"  [{e.id}] {e.doc_title}: {e.text[:140]}")


def cmd_record(args, settings):
    """Run the demo questions in every mode and keep exactly what came back."""
    questions = yaml.safe_load((ROOT / "corpus" / "demo_questions.yaml").read_text())
    store = open_store(settings)
    _require_extracted(store)
    embedder = make_embedder(settings.embedding_model)
    _confirm_cost(
        cost_of(settings.reasoning_model, 3000, 600) * len(questions) * len(MODES),
        settings, args.yes,
    )
    llm = _llm(settings)
    recorded = []
    for i, question in enumerate(questions, start=1):
        try:
            results = {
                mode: ask(store, embedder, llm, settings, question, mode).model_dump()
                for mode in MODES
            }
        except SpendCapExceeded:
            raise
        except LLMError as error:
            print(f"skipped {question!r}: {error}")
            continue
        recorded.append({"id": f"q{i}", "question": question, "results": results})
        print(f"recorded {i}/{len(questions)}: {question}")
    out = {
        "kind": "recorded",
        "recorded_on": date.today().isoformat(),
        "model": settings.reasoning_model,
        "questions": recorded,
    }
    (settings.data_dir / "replays.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_export_web(args, settings):
    """Write the static files the hosted demo reads."""
    target = ROOT / "frontend" / "public" / "data"
    target.mkdir(parents=True, exist_ok=True)
    data = GraphData.model_validate_json(settings.snapshot_path.read_text())
    (target / "graph.json").write_text(json.dumps(web_graph(data), ensure_ascii=False))
    (target / "replays.json").write_text((settings.data_dir / "replays.json").read_text())
    print(f"wrote {target}")


def cmd_eval(args, settings):
    from .evaluate import run

    _require_extracted(open_store(settings))
    run(settings, _llm(settings), args.yes)


def cmd_serve(args, settings):
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graphlight")
    sub = parser.add_subparsers(required=True)

    def add(name, func, help_text, yes=False):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        if yes:
            p.add_argument("--yes", action="store_true", help="do not ask before paid calls")
        return p

    add("fetch-corpus", cmd_fetch, "download the Wikipedia articles")
    add("ingest", cmd_ingest, "build the graph from the corpus (paid)", yes=True)
    add("build-demo", cmd_build_demo, "rebuild the scripted demo graph and answers")
    add("eval-retrieval", cmd_eval_retrieval, "measure vector evidence recall (no key needed)")
    p = add("load-neo4j", cmd_load_neo4j, "replace the Neo4j graph with the snapshot")
    p.add_argument("--if-empty", action="store_true", help="only when Neo4j holds no graph")
    p = add("ask", cmd_ask, "ask one question (paid)")
    p.add_argument("question")
    p.add_argument("--mode", choices=MODES, default="hybrid")
    add("record", cmd_record, "record the demo runs (paid)", yes=True)
    add("export-web", cmd_export_web, "write the static demo data")
    add("eval", cmd_eval, "run the evaluation (paid)", yes=True)
    p = add("serve", cmd_serve, "start the web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        args.func(args, Settings())
    except LLMError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
