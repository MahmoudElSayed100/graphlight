"""All settings, read from the environment. The API key is never stored here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("GRAPHLIGHT_ROOT", Path(__file__).resolve().parents[2]))


def _env(name: str, default: str) -> str:
    return os.environ.get(f"GRAPHLIGHT_{name}", default)


@dataclass(frozen=True)
class Settings:
    reasoning_model: str = field(
        default_factory=lambda: _env("REASONING_MODEL", "claude-sonnet-5-6")
    )
    bulk_model: str = field(default_factory=lambda: _env("BULK_MODEL", "claude-haiku-5-5"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    spend_cap_usd: float = field(default_factory=lambda: float(_env("SPEND_CAP_USD", "10")))
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    store: str = field(default_factory=lambda: _env("STORE", "snapshot"))
    neo4j_uri: str = field(default_factory=lambda: _env("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: _env("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD", "graphlight-local"))
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env("MAX_UPLOAD_BYTES", str(2_000_000)))
    )
    max_upload_chars: int = field(
        default_factory=lambda: int(_env("MAX_UPLOAD_CHARS", str(200_000)))
    )

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "spend.json"

    @property
    def snapshot_path(self) -> Path:
        return self.data_dir / "snapshot.json"

    @property
    def has_api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
