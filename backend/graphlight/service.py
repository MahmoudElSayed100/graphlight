"""One question, one mode: retrieve then answer."""

from __future__ import annotations

from .answer import answer
from .config import Settings
from .embed import Embedder
from .llm import LLM
from .models import AskResult, Mode
from .retrieve import retrieve
from .store.base import GraphStore

MODES: tuple[Mode, ...] = ("vector", "graph", "hybrid")


def ask(
    store: GraphStore, embedder: Embedder, llm: LLM, settings: Settings,
    question: str, mode: Mode,
) -> AskResult:
    found = retrieve(store, embedder, question, mode)
    return AskResult(retrieval=found, answer=answer(llm, settings.reasoning_model, found))
