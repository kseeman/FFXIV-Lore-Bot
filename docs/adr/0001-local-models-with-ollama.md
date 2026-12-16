# 0001 — Run everything on local models through Ollama

Date: 2026-10 · Status: accepted

## Context

The system needs an embedding model for retrieval and a chat model for
answering, generating training data, and being fine-tuned. Available hardware
is one consumer GPU (RTX 3080 Ti, 12 GB VRAM). The corpus is copyrighted game
text (see [0002](0002-keep-derived-game-text-private.md)), which means every
token of it that leaves the machine is a liability.

## Options considered

- **Hosted APIs (Claude, GPT, Gemini).** Stronger models, no VRAM limit — but
  every retrieval chunk and training pair would be shipped to a third party,
  recurring cost scales with the 71k-passage corpus, and a hosted model cannot
  be fine-tuned into an artifact this project owns end to end.
- **Raw transformers/llama.cpp serving.** Maximum control, but reimplements
  model management, quantization, and an inference server that Ollama already
  provides behind one localhost API.
- **Ollama (chosen).** One daemon serves both models over HTTP, handles
  quantized weights (the 12B chat model fits in 7.2 GB as QAT 4-bit), and a
  fine-tuned GGUF can be registered under a name and swapped in with a flag.

## Decision

All model calls go through a local Ollama daemon: `embeddinggemma` for
embeddings, `gemma4:12b-it-qat` for chat (thinking disabled — it tripled eval
latency for the same score). The client is ~60 lines of stdlib urllib; after
embedding, the embedder is unloaded (`keep_alive: 0`) so the chat model can
hold the GPU.

## Consequences

Game text never leaves the machine, inference is free, and the fine-tuned
model plugs into the same interface as the base one. The cost is model
quality: a 12 GB card caps us at small models, which made retrieval quality
(ADR [0004](0004-hybrid-retrieval-by-default.md)) and grounding the central
engineering problems. VRAM is a recurring constraint: embedder unloading,
QAT quantization, and training-time layer offload
([0008](0008-qlora-on-gemma-4-e4b.md)) all exist because of it.
