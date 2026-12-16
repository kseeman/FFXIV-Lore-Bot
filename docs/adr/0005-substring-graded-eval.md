# 0005 — Grade the eval by substring matching at temperature 0

Date: 2026-10, strengthened 2026-12 · Status: accepted

## Context

Every retrieval and model decision in this project was settled by the eval, so
the eval has to be cheap to run (it runs 194 model answers per pass), fully
deterministic, and trustworthy enough that a 3-point move means something.

## Options considered

- **LLM-as-judge.** Richer grading, but it adds a second model's variance to
  every score, costs a model call per answer, and on a 12 GB card the judge
  would be no smarter than the model being judged.
- **Exact-match / multiple-choice.** Deterministic, but free-form answers
  fail exact match constantly, and multiple choice measures recognition
  rather than recall.
- **Keyword substring matching (chosen), hardened against its own failure
  modes.** An answer passes if it mentions every `must_mention` group (any
  alternative within a group) and no `must_not_mention` word, lowercased,
  apostrophes normalized; the model answers at temperature 0 so reruns are
  identical.

## Decision

Questions are JSONL with keyword contracts, 97 of them, stratified two ways —
by category (main story, side content, descriptions, not-in-the-game,
multi-scene) and by expansion — so a score change can be localized. Substring
grading's known traps are enforced by tests over the committed file: a keyword
may not appear in its own question (else the question gives itself away), and
keywords that are substrings of common words ("Cid" ⊂ "decided", "Xande" ⊂
"Alexander") get phrase-boundary guards. "Not in the game" questions grade on
refusal phrasing, which is what caught the fine-tune's refusal regression.

## Consequences

An eval pass is free of judge noise and costs only local inference (~30 min).
The grading is crude for nuanced answers — a full report of every answer is
written per run for reading through, and the question-authoring rules are the
price of keeping substring grading honest. The stratification earned its keep:
the four-way comparison's headline findings (refusal collapse, expansion-skewed
memorization) are visible only in the strata.
