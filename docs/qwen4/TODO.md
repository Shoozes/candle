# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Instruction study

The 18-run comparison awaits a qualified Harness Bench multi-file adapter
and audited solver/judge access. Keep `501c574c` as the frozen baseline,
use the pinned attention oracle and registered blinded scoring rule, and
count only faults that survive the starting suite as new coverage.

### CUDA qualification remains on hold

After approval, qualify PLE hash/history and one gate/convolution component
on the RTX 4090. Require exact integer state, matching CPU inputs, chunking,
reset, refusal and continuation, with measured transfers and peak VRAM.

---
AI-edited: 2026-12-06 | agent=Codex/root | task=docs | change=keep only open Qwen4 tasks
