# Architecture decision records

Each record documents one decision that shaped the system: the situation that
forced a choice, the options considered with the reason each was rejected, the
choice made, and what it cost. Records are numbered in roughly the order the
decisions were made and are never rewritten — a reversed decision gets a new
record that supersedes the old one.

| # | Decision |
|---|----------|
| [0001](0001-local-models-with-ollama.md) | Run everything on local models through Ollama |
| [0002](0002-keep-derived-game-text-private.md) | Keep every artifact derived from game text private |
| [0003](0003-brute-force-vector-search.md) | Search embeddings by brute force instead of a vector database |
| [0004](0004-hybrid-retrieval-by-default.md) | Default to hybrid retrieval fused with reciprocal rank |
| [0005](0005-substring-graded-eval.md) | Grade the eval by substring matching at temperature 0 |
| [0006](0006-synthetic-pairs-from-the-corpus.md) | Generate training pairs from the corpus with the local model |
| [0007](0007-sft-split-by-passage.md) | Format training data to match inference and split it by passage |
| [0008](0008-qlora-on-gemma-4-e4b.md) | Fine-tune Gemma 4 E4B with QLoRA in a separate environment |
| [0009](0009-fastapi-with-documented-sampling.md) | Serve over FastAPI with documented sampling, bound to localhost |
