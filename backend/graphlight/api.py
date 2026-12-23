"""HTTP API. Without an API key it serves the demo; with one, live questions and uploads."""

from __future__ import annotations

import json
import logging
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, Settings
from .embed import make_embedder
from .ingest.chunk import stable_id
from .ingest.parse import UploadError, parse
from .ingest.pipeline import build_graph, merge_graphs
from .llm import ClaudeLLM, LLMError, SpendCapExceeded
from .models import Document, Mode
from .service import ask
from .store import SnapshotStore, open_store
from .web import web_graph

log = logging.getLogger("graphlight")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Mode = "hybrid"


def create_app(settings: Settings | None = None, store=None, llm=None, embedder=None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Graphlight", version="0.1.0")
    if store is None:
        store = open_store(settings)
        if isinstance(store, SnapshotStore):
            store.path = None  # uploads stay in memory; the committed snapshot is never edited
    live = llm is not None or settings.has_api_key
    if live and llm is None:
        llm = ClaudeLLM(
            settings.data_dir / "live_cache.jsonl", settings.spend_cap_usd, settings.ledger_path
        )
    lock = threading.Lock()
    state: dict = {"embedder": embedder, "graph": None}

    def get_embedder():
        if state["embedder"] is None:
            state["embedder"] = make_embedder(settings.embedding_model)
        return state["embedder"]

    def need_live():
        if not live:
            raise HTTPException(403, "Live mode needs ANTHROPIC_API_KEY. See the README.")

    def llm_failure(error: LLMError) -> HTTPException:
        log.warning("model call failed: %s", error)
        if isinstance(error, SpendCapExceeded):
            return HTTPException(429, "The spend cap for this server has been reached.")
        return HTTPException(502, "The model did not return a usable answer.")

    @app.get("/api/health")
    def health():
        data = store.export()
        return {
            "status": "ok", "live": live, "store": settings.store,
            "documents": len(data.documents), "entities": len(data.entities),
            "relations": len(data.relations),
        }

    @app.get("/api/graph")
    def graph():
        with lock:
            if state["graph"] is None:
                state["graph"] = web_graph(store.export())
            return state["graph"]

    @app.get("/api/replays")
    def replays():
        path = settings.data_dir / "replays.json"
        if path.exists():
            return json.loads(path.read_text())
        return {"kind": "recorded", "questions": []}

    @app.post("/api/ask")
    def ask_question(body: Question):
        need_live()
        import anthropic

        try:
            return ask(store, get_embedder(), llm, settings, body.question, body.mode)
        except LLMError as error:
            raise llm_failure(error) from error
        except anthropic.APIError as error:
            log.warning("API error: %s", type(error).__name__)
            raise HTTPException(502, "The Claude API request failed.") from error

    @app.post("/api/upload")
    def upload(file: UploadFile = File(...)):
        need_live()
        import anthropic

        name = (file.filename or "upload.txt").rsplit("/", 1)[-1][:120]
        raw = file.file.read(settings.max_upload_bytes + 1)
        try:
            text = parse(name, raw, settings.max_upload_bytes, settings.max_upload_chars)
        except UploadError as error:
            raise HTTPException(400, str(error)) from error
        doc = Document(id=stable_id("upload", name, text), title=name)
        try:
            new, rejected = build_graph(
                [(doc, text)], llm, get_embedder(), settings.bulk_model, settings.reasoning_model
            )
        except LLMError as error:
            raise llm_failure(error) from error
        except anthropic.APIError as error:
            log.warning("API error: %s", type(error).__name__)
            raise HTTPException(502, "The Claude API request failed.") from error
        with lock:
            store.save(merge_graphs(store.export(), new, get_embedder()))
            state["graph"] = None
        return {
            "title": name, "entities": len(new.entities), "relations": len(new.relations),
            "rejected": sum(r["reason"] != "passage_failed" for r in rejected),
            "failed_passages": sum(r["reason"] == "passage_failed" for r in rejected),
        }

    dist = ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return app
