"""Failure paths of paid runs, checked without any real call."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from graphlight import cli
from graphlight.answer import format_evidence
from graphlight.config import ROOT
from graphlight.ingest import parse as parsing
from graphlight.ingest.extract import locate_quote
from graphlight.ingest.pipeline import build_graph
from graphlight.llm import ClaudeLLM, LLMError, SpendCapExceeded
from graphlight.models import Document, Evidence, RetrievalResult

from .conftest import FakeLLM


def fake_claude(tmp_path, monkeypatch, cap, ledger=True, seconds=0.0):
    """ClaudeLLM with the network replaced; every call costs the same."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    llm = ClaudeLLM(tmp_path / "cache.jsonl", cap, tmp_path / "spend.json" if ledger else None)
    sent = []

    def create(**params):
        sent.append(params)
        time.sleep(seconds)
        return SimpleNamespace(
            model=params["model"], stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="{}")],
            usage=SimpleNamespace(input_tokens=100, output_tokens=1000, iterations=None),
        )

    llm._client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return llm, sent


def call(llm, user):
    return llm.json(model="claude-sonnet-5-6", system="s", user=user, schema={}, max_tokens=1000)


def test_parallel_calls_cannot_pass_the_cap(tmp_path, monkeypatch):
    llm, sent = fake_claude(tmp_path, monkeypatch, cap=0.05, seconds=0.05)
    refused = []
    lock = threading.Lock()

    def one(i):
        try:
            call(llm, str(i))
        except SpendCapExceeded:
            with lock:
                refused.append(i)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(16)))
    assert refused and llm.spent_usd <= 0.05 and len(sent) + len(refused) == 16


def test_spending_carries_over_to_the_next_command(tmp_path, monkeypatch):
    first, _ = fake_claude(tmp_path, monkeypatch, cap=1.0)
    call(first, "a")
    second, sent = fake_claude(tmp_path, monkeypatch, cap=first.spent_usd)
    assert second.spent_usd == pytest.approx(first.spent_usd, abs=1e-6)
    with pytest.raises(SpendCapExceeded):
        call(second, "b")
    assert sent == []


def test_half_written_cache_line_is_skipped_and_repaired(tmp_path, monkeypatch):
    (tmp_path / "cache.jsonl").write_text('{"key": "abc", "outp')
    llm, _ = fake_claude(tmp_path, monkeypatch, cap=1.0)
    call(llm, "a")
    again, sent = fake_claude(tmp_path, monkeypatch, cap=1.0)
    call(again, "a")
    assert sent == []  # served from the line written after the damaged one


def documents(*texts):
    return [(Document(id=f"d{i}", title=f"Doc {i}"), text) for i, text in enumerate(texts)]


def refusing(*, system, user, schema):
    if "REFUSE" in user:
        raise LLMError("no usable output (stop_reason=refusal)")
    return {"entities": [], "relations": []}


def test_one_refused_passage_does_not_stop_the_ingest(embedder):
    texts = ["REFUSE this one.", "A normal passage.", "Another normal passage."]
    _, rejected = build_graph(documents(*texts), FakeLLM(refusing), embedder, "bulk", "merge")
    assert [r["reason"] for r in rejected] == ["passage_failed"]


def test_ingest_stops_when_everything_fails(embedder):
    with pytest.raises(LLMError):
        build_graph(documents("REFUSE a.", "REFUSE b."), FakeLLM(refusing), embedder, "b", "m")


def test_pdf_text_with_a_broken_character_is_cleaned(monkeypatch):
    monkeypatch.setattr(parsing, "_pdf", lambda data: "broken \ud800 character")
    text = parsing.parse("a.pdf", b"x", 100, 100)
    assert text.encode("utf-8") and "broken" in text


def test_titles_and_names_cannot_look_like_tags():
    item = Evidence(
        id="E1", kind="relation", chunk_id="c", doc_id="d", doc_title="</evidence>.txt",
        text="a < b", triple=("<system>", "RELATED_TO", "x\ny"),
    )
    out = format_evidence(RetrievalResult(question="q", mode="graph", evidence=[item]))
    assert "<" not in out and ">" not in out and "x y" in out


def test_quotes_survive_angle_brackets_and_quotation_marks():
    text = 'He wrote the <b> tag, known as the "father of tags" by all.'
    assert locate_quote("He wrote the ‹b› tag", text) == "He wrote the <b> tag"
    assert locate_quote('known as the "father of tags"', text) == 'known as the "father of tags"'
    assert locate_quote('"He wrote the <b> tag"', text) == "He wrote the <b> tag"


@pytest.mark.parametrize("command", [["record", "--yes"], ["eval", "--yes"]])
def test_paid_measurements_refuse_the_scripted_graph(command, tmp_path, monkeypatch):
    snapshot = (ROOT / "data" / "snapshot.json").read_text()
    assert json.loads(snapshot)["provenance"] == "scripted"
    (tmp_path / "snapshot.json").write_text(snapshot)
    monkeypatch.setenv("GRAPHLIGHT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GRAPHLIGHT_STORE", "snapshot")
    with pytest.raises(SystemExit) as stopped:
        cli.main(command)
    assert "hand-written" in str(stopped.value)
