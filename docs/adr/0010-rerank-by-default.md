# 0010 — Rerank candidates by default, with an auditioned cross-encoder

Date: 2026-12 · Status: accepted

## Context

Hybrid fusion (ADR 0003) ranks passages by two cheap signals that never read
the question and passage together. A cross-encoder reranker does, at the cost
of a second model. The GPU is fully occupied by the chat model, so any
reranker must run on CPU (ONNX; ~0.6 s over 50 candidates). ADR 0003 had
deferred this as "another model on a full GPU"; the CPU path removed that
objection. The stage shipped opt-in first, pending evidence.

## Options considered

- **No reranking.** The baseline to beat: 75/97 grounded (v3).
- **MS MARCO MiniLM-L-6, the textbook choice.** Measured **69/97 — worse
  than no reranker**: web-search relevance does not transfer to
  proper-noun-dense quest dialogue. Rejected by the eval.
- **jina-reranker-v2-base-multilingual (chosen).** 77/97, the best grounded
  score at the time; the gains concentrated where fusion is weakest.
- **Guaranteed nomination quotas for synthetic passages.** Tried after the
  digest and arc layers landed: 86 → 85 on the 117-question eval, multi-scene
  unchanged, one trick-question regression. Rejected by the eval; reranking
  needs no help choosing synthetic passages when they deserve a seat.

## Decision

Reranking is on by default for `ask` and the server (`--no-rerank` / the
request's `rerank: false` turn it off); the model is the auditioned jina
cross-encoder, swappable via `--rerank-model`. The eval keeps the stage
explicit (`--rerank`) so configurations stay comparable.

The evidence, accumulated across every corpus stage on the 117-question eval
(v3): reranked beat plain hybrid at each step — 84 vs 82 before digests,
86 vs 79 after, 86 vs 81 with arcs — and when 6,000+ model-written passages
joined the index, plain hybrid got noisier (−3) while the reranker filtered
the additions into the project's best scores. The same config carried the 12B
reader to 94/117. The slower path earns its half second.

## Consequences

First reranked request downloads and loads the ONNX model (lazy, cached);
cold start aside, answers cost ~0.6 s more. The reranker is a third model to
version: its id is pinned in code and recorded here, and any replacement must
audition on the eval the way these two did — the MiniLM result is the
standing warning against trusting a component's reputation over a
measurement.
