# 0009 — The owner's machine is the target platform

Date: 2026-12 · Status: accepted

## Context

The project outlives the class: it is meant for personal use afterwards. Along
the way, larger-model fine-tuning (12B+) and cloud serving were both on the
table, and both would have shaped the system around hardware the owner only
borrows — a work AWS account, SageMaker GPUs.

## Options considered

- **Train and serve in the cloud.** Bigger models (a 12B or 26B fine-tune),
  faster epochs, an always-on endpoint — but every future update would depend
  on access that ends with the class, each experiment carries a bill, and a
  model that cannot be retrained on owned hardware goes stale at the first
  corpus update.
- **Hybrid: cloud training, local serving.** Workable (a 12B QLoRA exported
  at q4_k_m runs on the 12 GB card), and kept open as an optional experiment —
  but as a dependency it has the same expiry problem.
- **Local-first (chosen).** One consumer GPU (12 GB) bounds every design:
  model sizes, quantization, training recipe, serving.

## Decision

The whole lifecycle — corpus build, indexing, pair generation, QLoRA training,
evaluation, serving — runs on the owner's machine, and new work must keep it
that way. The production deployment is that machine (systemd unit under
`deploy/`, runbook in `docs/deployment.md`), run on demand. Other environments
(a demo laptop, an internal cloud instance) are supported as *copies*,
provisioned through git plus the private Hugging Face repos, never as the home
of anything unique.

## Consequences

Model choice is capped at what 12 GB can train (E4B) and serve (12B
quantized) — the measured cost at E4B is small (grounded: 72/97 vs the 12B's
74/97). In exchange, the system has no recurring cost, no expiring
credentials in its critical path, and a one-command update cycle when the
game patches. The cloud remains available for bounded experiments whose
artifacts come home as files.
