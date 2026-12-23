# Graphlight

**Ask a question about a set of documents and watch the answer travel through a knowledge graph, with every hop linked to the sentence that supports it.**

Live demo: *link added at publishing* · [![CI](https://github.com/MahmoudElSayed100/graphlight/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmoudElSayed100/graphlight/actions/workflows/ci.yml)

![A question is picked and the path lights up hop by hop across the graph](docs/img/demo.gif)

> **The demo runs on sample data.** Its graph and answers were typed by hand from real Wikipedia sentences. No language model produced them. The articles, chunking, embeddings, path search and passage retrieval are real. The full pipeline that builds a graph and writes answers with Claude is implemented and tested with a scripted stand-in, but **it has not yet been run against the real API**.

## Why this is interesting

- **Evidence is enforced, not requested.** An extracted relation is rejected unless its quote is a verbatim substring of the passage it came from. An answer claim is dropped unless every citation it names exists.
- **Three retrieval modes, one result type.** Vector, graph (up to three hops) and hybrid can be compared side by side, and the evaluation is designed to show where plain vector search wins.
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

## Results

**The comparison of the three modes has not been run.** It needs paid model calls, so there are no answer-quality, refusal, latency or cost numbers here.

One part runs without a key and was measured: how much of the evidence plain vector search retrieves, over the 40 real articles with `BAAI/bge-small-en-v1.5`, on the 30 answerable questions.

| Passages retrieved (k) | Single-hop evidence recall | Multi-hop evidence recall | Multi-hop questions with every fact |
|---|---|---|---|
| 3 | 100% | 70% | 7 of 15 |
| 6 | 100% | 73% | 8 of 15 |
| 10 | 100% | 90% | 13 of 15 |

Single-hop questions are easy for vector search. Questions that need two facts from different places are where it drops, which is the gap graph retrieval is meant to close. **Whether it does is untested**: the only graph available without a key was written by the same hand as the questions, so measuring graph retrieval on it would be rigged.

```bash
graphlight eval-retrieval      # the table above, no key
pip install -e ".[eval]" && graphlight ingest && graphlight eval    # full comparison, needs a key
```

**Method for the full run.** 45 questions, frozen in [`eval/questions.yaml`](eval/questions.yaml) before any measurement: 15 single-hop, 15 multi-hop, 15 unanswerable. For each mode it reports evidence recall (a gold fact counts when one evidence item contains all of its terms), answer correctness by an LLM judge, refusal rate, latency and cost, and writes 15 random judgements to a file to be checked by reading them. Raw results are in [`eval/results/`](eval/results/).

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

This answers over the sample graph until you build a real one. To do that (it prints a cost estimate, asks first, and stops at `GRAPHLIGHT_SPEND_CAP_USD`, default 10):

```bash
graphlight fetch-corpus         # already committed; only to refresh
graphlight ingest               # extract the graph with Claude
graphlight record               # record the demo questions
graphlight export-web           # refresh the static demo
```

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

- The demo's graph (47 entities, 49 relations) and answers are hand-written. It shows the interface and the retrieval, not extraction or answer quality.
- The Claude calls have never run against the real API.
- A quote check proves the sentence exists, not that it supports the relation. That still needs a reader or an evaluation.
- Entity linking matches names written in the question, so "the author of Note G" may find nothing.
- Only the first 12,000 characters of each article are used.
- Graph retrieval loads all entities to link a question, which is fine for thousands and not for millions.
- Uploads live in one shared graph with no accounts: run live mode for yourself, not on the public internet.
- Next: run the full evaluation, then use its failures to decide whether path ranking needs a reranker.

## Data and licence

Code: [MIT](LICENSE). Text in `corpus/pages/` and `data/` comes from Wikipedia under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); [`corpus/pages/manifest.json`](corpus/pages/manifest.json) lists every article with the exact revision used.
