# 0002 — Keep every artifact derived from game text private

Date: 2026-10 · Status: accepted

## Context

The corpus is Final Fantasy XIV dialogue and item text, extracted from the
community ffxiv-datamining CSVs. It is © SQUARE ENIX and not licensed for
redistribution. Nearly everything the system produces — the Parquet build, the
embedding index, eval reports that quote answers, generated training pairs,
and the fine-tuned weights themselves — contains or distills that text.

## Options considered

- **Treat only the raw corpus as restricted.** Simpler, but wrong: eval
  reports quote passages verbatim, training pairs paraphrase them one-to-one,
  and a fine-tuned model is a lossy copy. A leak through any derived artifact
  is the same leak.
- **Keep everything in the repository but private.** Git history makes
  accidental publication permanent; a public clone or a license change later
  would re-expose everything.
- **Draw the line at "derived from game text" (chosen)** and enforce it
  structurally, not by habit.

## Decision

Everything derived from game text lives under gitignored directories
(`.cache/`, `dist/`) and never enters git. The one remote copy, the Parquet
dataset, goes only to a private Hugging Face dataset — `xivlore push` refuses
to create a public repo. The API server binds to 127.0.0.1 by default, with
the licensing reason stated in `--help`. Hand-written files (code, the
97-question eval, docs) are the only things committed.

## Consequences

The repo can be public-ready while the data never is. Collaborators must
rebuild the corpus locally (`fetch → build → index`, ~40 minutes), which is
automated and deterministic for a given snapshot commit. Deployment anywhere
(see the planned AWS doc) inherits the constraint: internal-only, never a
public endpoint.
