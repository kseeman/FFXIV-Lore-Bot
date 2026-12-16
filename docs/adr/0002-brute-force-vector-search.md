# 0002 — Search embeddings by brute force instead of a vector database

Date: 2026-10 · Status: accepted

## Context

Retrieval needs nearest-neighbor search over the embedded corpus: 71,249
passages × 768 dimensions ≈ 210 MB of float32. Every RAG question, eval run,
and API request goes through it.

## Options considered

- **A vector database (Chroma, Qdrant, pgvector).** The default choice at
  scale — but it adds a service to run, a schema to migrate, and an
  approximate index (HNSW) whose recall is a tunable to worry about, for a
  corpus that fits comfortably in RAM.
- **FAISS or similar ANN library.** Faster than brute force, no extra service,
  but still approximate and still a dependency; unnecessary until latency says
  otherwise.
- **Exact brute force with numpy (chosen).** One matrix–vector product per
  query, exact by construction, zero infrastructure.

## Decision

The index is a numpy matrix memory-mapped from disk plus a JSON sidecar of
chunk metadata. A query is one normalized dot product over all 71k rows —
single-digit milliseconds, far below the chat model's seconds. Keyword search
(for [0003](0003-hybrid-retrieval-by-default.md)) uses SQLite FTS5/BM25, also
serverless, in the same index directory.

## Consequences

Exact results, trivial rebuilds (`xivlore index` re-embeds everything,
~35 min, GPU-bound), no services to operate, and the whole retrieval stack is
readable in one sitting — which mattered when a cross-thread SQLite bug
surfaced under the API server's worker threads. The approach stops scaling
somewhere around millions of passages; at 71k it is nowhere near the limit.
