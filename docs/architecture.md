# Architecture overview

The system at a glance: what the pieces are, how data flows between them, and
where each decision is documented. Details live in the [README](../README.md)
(one section per command) and in [docs/adr/](adr/README.md) (one record per
decision); this page is the map.

## The system in one picture

```
  xivapi/ffxiv-datamining (CSV mirror of the game's text sheets)
        │ fetch, build
        ▼
  dist/ ─ the corpus ──────────────────────────────┐
  transcripts · dialogue · descriptions            │ push / pull
  + digests, arcs (model-written, gated)           ▼
        │                              private HF dataset repo
        │ index                        (the only channel a build
        ▼                               travels between machines)
  .cache/index/ ─ embeddings + SQLite FTS over ~77K passages
        │
        │                 ┌─ question ─ ask (CLI) / POST /ask (API)
        ▼                 ▼
  hybrid retrieval (vector + keyword, rank-fused)  → 50 candidates
        ▼
  cross-encoder reranker (ONNX, CPU)               → best k passages
        ▼
  chat model via Ollama ─ gemma4:e4b-it-qat, or the QLoRA tune
        ▼                 ▲
  answer with cited passages
                          │ ollama create (GGUF export)
  corpus ─ qa → sft ──────┤
         └ refusals ──────┘ train/qlora.py (QLoRA, separate uv project)
```

Two loops close over this pipeline. The **eval** (`xivlore eval`) runs 117
graded questions through it with and without retrieval, stratified by category
and expansion, at temperature 0 — every default in the diagram (hybrid search,
the reranker and its model, the digests and arcs existing at all) was chosen
or kept because this instrument said so. The **memorization check**
(`xivlore recall`) quizzes a tuned model bare on trained-on versus held-out
passages, measuring what fine-tuning actually put into the weights.

## Stages

**Corpus** ([README → Corpus builder](../README.md#corpus-builder-xivlore)).
`fetch` sparse-clones the datamining CSVs; `build` compiles the English text
into Parquet configs under `dist/` with a manifest recording the upstream
commit and game patch. Each source lives under `src/xivlore/sources/`.

**Synthetic passages** ([README → Lore digests](../README.md#lore-digests-xivlore-digest),
[Arc digests](../README.md#arc-digests-xivlore-arcs)). Game text scatters its
story across scenes, so no single passage answers an enumeration question.
`digest` has the local model distill each transcript into standalone prose;
`arcs` writes one level up, stating what a questline established in the
meta-vocabulary questions actually use. Both are gated for faithfulness — a
proper noun the source never states rejects the digest — and join the corpus
as ordinary configs.

**Distribution** ([README → Corpus builder](../README.md#corpus-builder-xivlore),
`src/xivlore/hub.py`). `push` uploads `dist/` to a private Hugging Face
dataset and refuses a public one; `pull` downloads it on a machine that
shouldn't rebuild. The fine-tuned model travels a parallel private model repo
(see [deployment.md](deployment.md)).

**Index and retrieval** ([README → Asking questions](../README.md#asking-questions-xivlore-ask);
ADRs [0002](adr/0002-brute-force-vector-search.md),
[0003](adr/0003-hybrid-retrieval-by-default.md)). `index` embeds every passage
with embeddinggemma into `.cache/index/`; search is brute-force over the
embeddings fused with SQLite full-text results. Code under `src/xivlore/rag/`.

**Reranking** ([README → Reranking](../README.md#reranking-on-by-default);
ADR [0010](adr/0010-rerank-by-default.md)). First-stage search never reads
question and passage together; a 278M cross-encoder reads the top 50 with the
question and keeps the best k. On by default because it won at every corpus
stage — and the textbook alternative measured worse than no reranker at all.

**Answering and serving** ([README → Serving answers](../README.md#serving-answers-xivlore-serve);
ADRs [0001](adr/0001-local-models-with-ollama.md),
[0008](adr/0008-fastapi-with-documented-sampling.md)). The model answers from
the retrieved passages, citing each. `serve` puts the same pipeline behind
FastAPI on localhost with OpenAPI docs; answers sample at temperature 0.2 (low
variance for grounded facts), the eval at 0 (reproducible scores).

**Fine-tuning** ([README → Training pairs](../README.md#training-pairs-xivlore-qa)
through [Fine-tuning](../README.md#fine-tuning-train); ADRs
[0005](adr/0005-synthetic-pairs-from-the-corpus.md),
[0006](adr/0006-sft-split-by-passage.md),
[0007](adr/0007-qlora-on-gemma-4-e4b.md)). `qa` writes Q/A pairs from the
corpus; `sft` formats them for training and splits them **by passage** so the
holdout is honest; `refusals` adds unanswerable questions so tuning doesn't
erase "the game text doesn't say". `train/qlora.py` QLoRA-tunes Gemma 4 E4B,
exports a GGUF, and hands it back to Ollama, where `--chat-model` makes base
and tuned comparable everywhere.

**Deployment** ([deployment.md](deployment.md); ADR
[0009](adr/0009-local-first-target-platform.md)). A local machine with a 12 GB
GPU is the production environment: systemd unit, `/health` endpoint, and a
documented bring-up that also runs on an Apple Silicon laptop for demos.

## What lives where

The boundary is copyright ([README → Copyright](../README.md#copyright)): the
game text is © SQUARE ENIX, so everything that contains or distills it stays
out of git and off public hosts.

| Location | Contents |
|---|---|
| git (this repo) | code, docs, ADRs, eval questions and short answers |
| `dist/` (untracked) | the built corpus; mirrored to the private HF dataset |
| `.cache/` (untracked) | raw CSVs, index, Q/A pairs, eval reports, adapters, GGUF |
| private HF dataset | the corpus, as `push` uploaded it |
| private HF model repo | the current best tune (GGUF + Modelfile); earlier tunes in its history |
