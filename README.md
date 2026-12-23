# Graphlight

**Ask a question about a set of documents and watch the answer travel through a knowledge graph, with every hop linked to the sentence that supports it.**

**[Live demo](https://elsayed.engineer/graphlight/)** · [![CI](https://github.com/MahmoudElSayed100/graphlight/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmoudElSayed100/graphlight/actions/workflows/ci.yml)

![A question is picked and the path lights up hop by hop across the graph](docs/img/demo.gif)

<p>
  <img src="docs/img/screenshot-light.png" alt="The same answer in the light theme" width="73%">
  <img src="docs/img/screenshot-phone.png" alt="The graph and answer on a phone" width="21.5%">
</p>

The hosted demo is scripted: its graph and answers were written by hand from real Wikipedia sentences, while the search and path finding run on the real code.

## Why this is interesting

- **Evidence is enforced, not requested.** An extracted relation is rejected unless its quote is a verbatim substring of the passage it came from. An answer claim is dropped unless every citation it names exists.
- **Three retrieval modes, one result type.** Vector, graph (up to three hops) and hybrid can be compared side by side on the same question.
- **One storage interface, two backends.** The same test suite runs against Neo4j 5 and a read-only JSON snapshot, so the hosted demo needs no server, database or key.

## Architecture

```mermaid
flowchart LR
  A[Articles, PDF, TXT, MD] --> B[Chunks with stable IDs]
  B --> C[Claude: entities and relations<br/>as structured output]
  C --> D{Quote found<br/>in the chunk?}
  D -- no --> X[Rejected and logged]
  D -- yes --> E[Entity resolution<br/>rules, embeddings, LLM for doubtful pairs]
  E --> F[(Neo4j or JSON snapshot)]
  B --> G[Local embeddings<br/>bge-small]
  G --> F
  Q[Question] --> R[Retrieve<br/>vector / graph / hybrid]
  F --> R
  R --> S[Claude: claims with citations]
  S --> T{Citations exist?}
  T --> U[React + sigma.js]
```

## Evaluation

**What it measures.** 45 questions over 40 Wikipedia articles, frozen in [`eval/questions.yaml`](eval/questions.yaml) before any measurement: 15 single-hop, 15 multi-hop, 15 unanswerable. Every question runs in all three modes, and each mode is scored on evidence recall, answer correctness (an LLM judge, with 15 random judgements written to a file to check by hand), refusals, latency and cost.

```bash
pip install -e ".[eval]"
graphlight ingest && graphlight eval     # needs an API key; prints a cost estimate and asks first
```

**The vector baseline.** This part needs no key: how much of the evidence plain vector search finds, with `BAAI/bge-small-en-v1.5`, on the 30 answerable questions (`graphlight eval-retrieval`).

| Passages retrieved (k) | Single-hop recall | Multi-hop recall | Both facts found, when one passage can hold both | Both facts found, when two passages are needed |
|---|---|---|---|---|
| 3 | 100% | 70% | 7 of 10 | 0 of 5 |
| 6 | 100% | 73% | 7 of 10 | 1 of 5 |
| 10 | 100% | 90% | 9 of 10 | 4 of 5 |

Vector search does well when the answer sits in one passage and struggles when it has to join two. That is the gap graph retrieval aims at. Read it as a direction, not a proof: five questions is a very small group, and a fact counts as found when one passage contains its keywords, which is a loose match. Raw results are in [`eval/results/`](eval/results/).

## Quickstart

No key needed:

```bash
git clone https://github.com/MahmoudElSayed100/graphlight
cd graphlight
docker compose up demo          # http://localhost:8000
```

Without Docker (Python 3.11+, Node 22+):

```bash
pip install -e .
(cd frontend && npm ci && npm run build)
graphlight serve
```

### Live mode

Free-text questions and uploading your own PDF, TXT or Markdown, on Neo4j:

```bash
export ANTHROPIC_API_KEY=...
docker compose up live          # http://localhost:8000
```

It starts with the demo graph. To build a real one from the articles, run these on the host and load the result:

```bash
pip install -e .
graphlight ingest               # extract the graph with Claude
graphlight record               # record the demo questions
graphlight export-web           # refresh the static demo
docker compose run --rm live graphlight load-neo4j    # replace the graph in Neo4j
```

Paid commands print a cost estimate and ask first. Together they stop at `GRAPHLIGHT_SPEND_CAP_USD` (default 10); the running total is kept in `data/spend.json` (delete it to start again). Uploads and the graph stay in a Docker volume between restarts.

Models are set in one place: `GRAPHLIGHT_REASONING_MODEL` (default `claude-sonnet-5-6`) and `GRAPHLIGHT_BULK_MODEL` (default `claude-haiku-5-5`).

### Tests

```bash
pip install -e ".[dev]"
pytest
docker compose up -d neo4j      # this database is wiped by the tests
GRAPHLIGHT_TEST_NEO4J_URI=bolt://localhost:7687 pytest
```

## Design decisions

| Decision | Why | Rejected |
|---|---|---|
| A verbatim quote on every edge | Cheap, exact check against invented facts | Trusting the model's confidence score |
| Paths ranked by the similarity of each edge's sentence to the question, with a hop penalty and a hub penalty | Explainable: you can read why a path won | Letting an LLM write Cypher: harder to bound, and an injection target |
| Names merged by rules first, then embeddings, then an LLM for doubtful pairs, all logged | Most merges are free and inspectable; people with conflicting first names can never merge, whatever a model says | Embedding threshold alone, which joins different Babbages and Booths |
| Local embeddings | Only text generation needs a key | A hosted embedding API |
| Path expansion in Python over a small store interface | One implementation of the ranking for both backends | Neo4j GDS procedures, which the snapshot could not mirror |
| Static site for the demo | Costs nothing and has nothing to attack | A hosted server holding a key |
| No RAG framework | The retrieval logic is the point of the project | LangChain or LlamaIndex |

## Limitations

- The Claude pipeline is tested against a scripted stand-in and has not yet run against the real API, so there are no answer-quality scores here.
- A quote check proves the sentence exists, not that it supports the relation. That still needs a reader or an evaluation.
- Entity linking matches names written in the question, so "the author of Note G" may find nothing.
- Only the first 12,000 characters of each article are used.
- Graph retrieval loads all entities to link a question, which is fine for thousands and not for millions.
- Uploads live in one shared graph with no accounts: run live mode for yourself, not on the public internet.
- Next: run the full evaluation, then use its failures to decide whether path ranking needs a reranker.

## Data and licence

Code: [MIT](LICENSE). The text in `corpus/pages/`, `corpus/demo/graph.yaml`, `data/` and `frontend/public/data/` comes from Wikipedia under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It was changed: articles are shortened, with headings and reference sections removed. [`corpus/pages/manifest.json`](corpus/pages/manifest.json) lists every article with the exact revision used. Bundled in `frontend/src/kit/`: Space Grotesk and JetBrains Mono (SIL Open Font License) and Lenis (MIT).
