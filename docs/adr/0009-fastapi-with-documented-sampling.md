# 0009 — Serve over FastAPI with documented sampling, bound to localhost

Date: 2026-12 · Status: accepted

## Context

The system needs a real API endpoint (not just a CLI), with request
validation, discoverable documentation, and an explicit, defensible sampling
configuration.

## Options considered

- **Flask / raw ASGI.** Lighter, but request validation and API docs would be
  hand-rolled.
- **Gradio/Streamlit demo UI.** Quick to demo, but it is an app, not an API —
  no contract another client could consume.
- **FastAPI (chosen).** Pydantic validates every request field (k bounds,
  temperature range, search mode enum), and the OpenAPI UI at `/docs` is both
  the documentation and the demo surface for free.

Sampling: temperature 0 everywhere would be maximally reproducible but
noticeably stilted for prose answers; high temperature trades away factual
precision, which is the product. The API defaults to **0.2** — low variance
suited to grounded factual answers — and documents the reasoning in the module
docstring and README. Requests may override it per call; the eval keeps its
own temperature 0 ([0005](0005-substring-graded-eval.md)) so scores stay
deterministic.

## Decision

`xivlore serve`: `POST /ask` (question, k, search mode, rag on/off,
temperature) returning the answer plus cited sources with scores; `GET
/health` reporting index size, staleness, and models. The index loads once at
startup; each request embeds only the question and unloads the embedder. The
server binds 127.0.0.1 by default because the corpus is not licensed for
public serving ([0002](0002-keep-derived-game-text-private.md)).

## Consequences

The endpoint satisfies the production-environment requirement with ~90 lines
plus tests. Serving from worker threads surfaced a real bug — the FTS5
connection was created on the main thread — caught by the test suite and fixed
with a documented `check_same_thread=False` on the read-only connection.
`rag: false` in the same endpoint makes the base-vs-grounded contrast a
two-request demo.
