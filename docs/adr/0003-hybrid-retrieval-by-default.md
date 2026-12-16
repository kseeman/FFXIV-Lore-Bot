# 0003 — Default to hybrid retrieval fused with reciprocal rank

Date: 2026-12 (modes added 2026-10) · Status: accepted

## Context

Lore questions split into two shapes: paraphrased ones ("who razed the Sultana's
city?") that need semantic similarity, and proper-noun ones ("who is Xande?")
where the exact token is the whole signal. FFXIV is dense with invented names
that embedding models represent poorly.

## Options considered

- **Vector-only.** Handles paraphrase; misses rare proper nouns — the
  embedder has no meaningful vector for "Y'shtola".
- **Keyword-only (BM25).** Nails proper nouns; blind to paraphrase and
  synonyms.
- **Vector with a re-ranker model.** Another model on a full GPU; deferred.
- **Hybrid: run both, fuse with reciprocal rank fusion (chosen).** Each
  ranker contributes `1/(60+rank)` over its top 50; scores need no
  cross-ranker calibration because only ranks are used.

## Decision

`hybrid` is the default search mode everywhere; `vector` and `keyword` stay
selectable (`--search`) for comparison. The decision was made by measurement,
twice: hybrid 38/51 vs vector 35/51 on the first eval set, then hybrid 74/97
vs vector 63/97 (12B) on the stratified one — an 11-point gap, concentrated
exactly where predicted, in proper-noun side content.

## Consequences

The default answers more questions at negligible latency cost (one extra
SQLite query). RRF scores look tiny (~0.016–0.03) and are not comparable to
cosine scores — the API exposes them as-is, documented. Running FTS5 under
FastAPI's worker threads required `check_same_thread=False` on the read-only
connection; the server tests caught that before production.
