# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Mixed-format and ternary compression

1. **Implement the tiny mixed-format CPU admission fixture.** Follow the
   [admission plan](CPU_ADMISSION.md). Done when one model-free Windows CPU
   test verifies both pinned files, exact BF16 lookup and packed CPU output
   against ggml, retained-handle reads, and early refusal of wrong identity,
   dtype, geometry, row or MTP span. Record separate disk, startup I/O and
   buffer counts. Full downloads and CUDA remain held.
2. **Qualify one mixed-format CPU profile after approval.** Bind the
   exporter and file identities, prove packed readback and numerical
   parity, measure resident memory, and use the sealed calibration
   selection for adaptive holdout grading.
3. **Trial ternary storage for one role after mixed-format qualification.**
   Bind the new packing, compare held-out quality and actual resident and
   serialized bytes, and qualify recovery separately if quality misses.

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
AI-edited: 2026-12-06 | agent=Codex/root | task=docs | change=queue the tiny mixed-format CPU admission fixture
