"""Download the Wikipedia corpus once, keeping revision IDs for attribution."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx

from .ingest.chunk import stable_id
from .models import Document

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "Graphlight/0.1 (Wikipedia corpus downloader)"
LICENSE = "CC BY-SA 4.0"
# Sections that are lists of links or references, not prose.
SKIP = {
    "see also", "references", "notes", "further reading", "external links", "bibliography",
    "citations", "sources", "footnotes", "works cited", "publications", "selected publications",
    "selected works", "explanatory notes", "general and cited references",
}


def strip_sections(text: str, max_chars: int) -> str:
    """Drop reference sections and headings; stop at a paragraph once max_chars is reached."""
    kept: list[str] = []
    skipping_level = 0
    size = 0
    for line in text.split("\n"):
        heading = re.match(r"^(=+)\s*(.*?)\s*=+\s*$", line)
        if heading:
            level = len(heading[1])
            if skipping_level and level > skipping_level:
                continue
            skipping_level = level if heading[2].lower() in SKIP else 0
            continue
        if skipping_level or not line.strip():
            continue
        if size + len(line) > max_chars:
            break
        kept.append(line.strip())
        size += len(line)
    return "\n\n".join(kept)


def _get(client: httpx.Client, params: dict, attempts: int = 6) -> httpx.Response:
    """GET the API, waiting as long as it asks when it is busy."""
    for _ in range(attempts):
        response = client.get(API, params=params)
        if response.status_code != 429:
            break
        time.sleep(min(int(response.headers.get("retry-after", "30")) + 1, 120))
    return response


def fetch(titles: list[str], out_dir: Path, max_chars: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    record = out_dir / "manifest.json"
    manifest = json.loads(record.read_text()) if record.exists() else []
    done = {m["requested"] for m in manifest}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client:
        for title in titles:
            if title in done:  # already downloaded: keep the recorded revision
                continue
            response = _get(client, {
                "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
                "prop": "extracts|revisions", "explaintext": "1", "rvprop": "ids|timestamp",
                "titles": title,
            })
            response.raise_for_status()
            page = response.json()["query"]["pages"][0]
            if page.get("missing"):
                raise RuntimeError(f"no Wikipedia article called {title!r}")
            revision = page["revisions"][0]
            slug = re.sub(r"[^a-z0-9]+", "-", page["title"].lower()).strip("-")
            (out_dir / f"{slug}.txt").write_text(strip_sections(page["extract"], max_chars) + "\n")
            manifest.append({
                "file": f"{slug}.txt",
                "requested": title,
                "title": page["title"],
                "revision_id": str(revision["revid"]),
                "revision_time": revision["timestamp"],
                "url": f"https://en.wikipedia.org/w/index.php?oldid={revision['revid']}",
                "license": LICENSE,
            })
            record.write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"fetched {page['title']} @ {revision['revid']}", flush=True)
            time.sleep(2)


def load(corpus_dir: Path) -> list[tuple[Document, str]]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    return [
        (
            Document(
                id=stable_id(m["title"]), title=m["title"], source_url=m["url"],
                revision_id=m["revision_id"], license=m["license"],
            ),
            (corpus_dir / m["file"]).read_text(),
        )
        for m in manifest
    ]
