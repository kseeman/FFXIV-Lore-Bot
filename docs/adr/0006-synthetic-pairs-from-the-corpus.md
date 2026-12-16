# 0006 — Generate training pairs from the corpus with the local model

Date: 2026-12 · Status: accepted

## Context

Fine-tuning needs question/answer pairs about FFXIV lore. None exist at the
needed scale, and hand-writing them does not scale past the ~100 the eval
already holds (which must stay out of training anyway).

## Options considered

- **Scrape community wikis.** More interpretive text, but different licensing,
  different voice, and no traceability from a pair back to a canonical source.
- **Generate with a hosted frontier model.** Better questions, but ships the
  corpus to a third party ([0002](0002-keep-derived-game-text-private.md)) and
  costs per token at 71k-passage scale.
- **Self-instruct with the local chat model (chosen).** The 12B reads one
  retrieval chunk at a time and writes 1–3 grounded pairs as JSON.

## Decision

`xivlore qa` iterates the exact chunks the index embeds, so every pair carries
its `chunk_id` — the link that later lets eval results split into trained-on
vs held-out sources. Long runs are resumable (one JSONL record per chunk,
flushed; done chunks skipped on rerun) and sampling is seeded, so a `--limit`
run is a reproducible corpus sample. The prompt forbids context-dependent
referents ("this passage", "the speaker") — added after a smoke run produced
them — and a parse failure is recorded rather than retried.

The first production run: 10,000 passages → 24,296 pairs in 6.5 h on the
local GPU (2.4 s/passage), 1.3% parse failures, 0.7% vague pairs that the
formatter filters downstream.

## Consequences

Training data is free, private, and traceable to its source passage. Its
quality is bounded by the 12B's reading of one chunk at a time: questions skew
easy and extractive, every answer is confident — no refusal examples exist —
which the four-way eval later exposed as a real cost
([0008](0008-qlora-on-gemma-4-e4b.md)).
