# 0007 — Format training data to match inference and split it by passage

Date: 2026-12 · Status: accepted

## Context

The generated pairs need converting into trainer input, and the project's
central experiment — does fine-tuning inject knowledge, or only style? —
requires a holdout the model has provably never seen.

## Options considered

- **Train with a bespoke system prompt.** Common, but then eval-time behavior
  measures prompt mismatch as much as learning. Training uses the exact
  system message the no-retrieval path uses at inference, so the eval setting
  is the training setting.
- **Split train/holdout by pair.** The obvious split leaks: two pairs
  generated from the same passage are near-duplicates, so a pair-level
  holdout is partially memorized by proxy.
- **Split by passage (chosen), seeded.** All pairs from one chunk land on the
  same side, 10% of chunks held out, deterministic for a seed.

## Decision

`xivlore sft` emits conversational-format JSONL (`messages`:
system/user/assistant) that TRL, axolotl, and unsloth accept directly, keeps
`chunk_id` on every example, drops pairs that use vague referents (unanswerable
without the passage), and writes `train.jsonl` / `holdout.jsonl` split by
chunk. From the 10k-passage run: 21,646 training pairs from 8,851 passages,
2,433 held-out pairs from 983 passages, 217 vague pairs dropped, zero chunk
overlap (verified).

## Consequences

The holdout is honest, the memorization experiment is a file comparison away,
and the formatter is pure Python — fast, tested, re-runnable. Filtering vague
pairs costs ~1% of data. One deliberate exclusion: questions legitimately
naming "the quest «X»" are kept; only context-dependent referents are dropped.
