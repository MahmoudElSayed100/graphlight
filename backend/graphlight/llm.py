"""The only place that talks to Claude: structured output, cache, cost and spend cap."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Protocol

from .models import Usage

# USD per million tokens (input, output). Source: Anthropic pricing page, December 2026.
# Haiku 5.5 is billed higher above 100k prompt tokens; chunks here are far below that.
PRICES = {
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-6": (4.00, 20.00),
}
_FALLBACK_PRICE = (10.00, 50.00)  # unknown model: assume expensive so the cap stays safe


class LLMError(RuntimeError):
    pass


class SpendCapExceeded(LLMError):
    pass


class LLM(Protocol):
    def json(
        self, *, model: str, system: str, user: str, schema: dict, max_tokens: int = 4000
    ) -> tuple[dict, Usage]: ...


def cost_of(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES.get(model, _FALLBACK_PRICE)
    return (input_tokens * inp + output_tokens * out) / 1_000_000


class ClaudeLLM:
    """Calls Claude once per distinct request; identical requests are served from disk.

    The cache file is the raw record of every model output. The spend cap covers everything
    recorded in the ledger file, across commands and server restarts, and each call reserves its
    worst case before it is sent, so parallel calls cannot pass the cap together.
    """

    def __init__(self, cache_path: Path | None, spend_cap_usd: float, ledger: Path | None = None):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set. See the README for live mode.")
        import anthropic

        self._client = anthropic.Anthropic(max_retries=5)
        self.spend_cap_usd = spend_cap_usd
        self._ledger = ledger
        self.spent_usd = 0.0
        if ledger and ledger.exists():
            self.spent_usd = float(json.loads(ledger.read_text())["spent_usd"])
        self._reserved = 0.0
        self._lock = threading.Lock()
        self._cache_path = cache_path
        self._cache: dict[str, dict] = {}
        if cache_path and cache_path.exists():
            for line in cache_path.read_text(errors="replace").splitlines():
                try:
                    record = json.loads(line)
                    self._cache[record["key"]] = record
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # half-written by an interrupted run

    def json(self, *, model, system, user, schema, max_tokens=4000):
        key = hashlib.sha256(
            json.dumps([model, system, user, schema, max_tokens], sort_keys=True).encode()
        ).hexdigest()
        if key in self._cache:
            record = self._cache[key]
            return record["output"], Usage(**record["usage"])
        output, usage = self._call(model, system, user, schema, max_tokens)
        with self._lock:
            record = {"key": key, "output": output, "usage": usage.model_dump()}
            self._cache[key] = record
            if self._cache_path:
                self._append(json.dumps(record, ensure_ascii=False))
        return output, usage

    def _append(self, line: str) -> None:
        path = self._cache_path
        path.parent.mkdir(parents=True, exist_ok=True)
        torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
        with path.open("a") as handle:
            handle.write(("\n" if torn else "") + line + "\n")

    def _reserve(self, amount: float) -> None:
        with self._lock:
            if self.spent_usd + self._reserved + amount > self.spend_cap_usd:
                raise SpendCapExceeded(
                    f"spent ${self.spent_usd:.2f}; the next call could pass the "
                    f"${self.spend_cap_usd:.2f} cap (GRAPHLIGHT_SPEND_CAP_USD)"
                )
            self._reserved += amount

    def _settle(self, reserved: float, cost: float) -> None:
        with self._lock:
            self._reserved -= reserved
            self.spent_usd += cost
            if self._ledger and cost:
                self._ledger.parent.mkdir(parents=True, exist_ok=True)
                self._ledger.write_text(json.dumps({"spent_usd": round(self.spent_usd, 6)}))

    def _call(self, model, system, user, schema, max_tokens) -> tuple[dict, Usage]:
        params = dict(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
        if model.startswith("claude-sonnet-5-6"):
            # Server-side fallback if a safety classifier declines a request.
            params["betas"] = ["server-side-fallback-2026-07-01"]
            params["fallbacks"] = "default"
        input_bound = (len(system) + len(user) + len(json.dumps(schema))) // 3 + 500
        worst_case = cost_of(model, input_bound, max_tokens)
        last_stop = None
        for _ in range(2):
            self._reserve(worst_case)
            cost = 0.0
            try:
                started = time.perf_counter()
                response = self._client.beta.messages.create(**params)
                latency = (time.perf_counter() - started) * 1000
                cost = _billed(model, response)
            finally:
                self._settle(worst_case, cost)
            u = response.usage
            last_stop = response.stop_reason
            if response.stop_reason == "end_turn":
                text = [b.text for b in response.content if b.type == "text"][-1]
                return json.loads(text), Usage(
                    model=response.model,
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    cost_usd=cost,
                    latency_ms=latency,
                )
            if response.stop_reason != "schema_enforcement_failed":
                break
        raise LLMError(f"no usable output from {model} (stop_reason={last_stop})")


def _billed(model: str, response) -> float:
    """Cost of one request. With a server-side fallback every attempt is billed."""
    attempts = getattr(response.usage, "iterations", None) or []
    total = sum(
        cost_of(getattr(a, "model", None) or response.model, a.input_tokens, a.output_tokens)
        for a in attempts
    )
    usage = response.usage
    return total or cost_of(model, usage.input_tokens, usage.output_tokens)
