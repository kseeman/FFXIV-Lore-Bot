# 0008 — Fine-tune Gemma 4 E4B with QLoRA in a separate environment

Date: 2026-12 · Status: accepted

## Context

The fine-tune must run on the 12 GB card, produce a model the existing Ollama
pipeline can serve, and support a fair comparison against the untuned baseline.

## Options considered

- **Full fine-tuning.** ~42 GB VRAM for E4B; impossible here.
- **QLoRA on the 12B chat model.** Would match the production model, but its
  4-bit weights alone are ~7 GB and training overhead does not fit in 12 GB.
- **QLoRA on Gemma 4 E4B (chosen).** 4.5B effective parameters, ~10 GB
  training footprint, same model family and chat template as the rest of the
  stack.
- **Comparison design:** keeping the existing 12B baselines would confound
  model size with fine-tuning, so the baselines were re-run on E4B
  (`--chat-model` flag added for this) and the four-way comparison runs
  entirely on E4B. The 12B remains the default serving model.

Toolchain: unsloth over raw PEFT/TRL for its single-GPU memory work and
one-call GGUF export. unsloth caps at Python 3.13 while the project runs 3.14,
so training is a separate uv project under `train/` rather than a dependency
of xivlore — the training stack (torch/CUDA/triton) also has no place in the
serving dependency tree.

## Decision

`train/qlora.py`: E4B in 4-bit, LoRA r=16 on language layers only (vision
tower frozen), loss on assistant turns only, one epoch over 21,646 pairs,
`offload_layers="auto"` because the desktop's ~2 GB leaves the load just short
of fitting. Export merges the adapter and converts to Q8_0 GGUF; `ollama
create xivlore-e4b` registers it for every xivlore command via `--chat-model`.

Measured: 62 min/epoch at ~1.4 s/step, loss 3.8 → 2.04.

## Consequences

The four-way result (bare/RAG × base/tuned: 3→8 and 72→66 of 97) is clean
because every arm shares the base model. Fine-tuning tripled bare recall but
cost RAG points, most visibly collapsing "not in the game" refusals 4/4 → 1/4 —
traceable to the all-confident training data of
[0006](0006-synthetic-pairs-from-the-corpus.md). The obvious follow-up, mixing
refusal examples into training, has a record waiting when it happens.
