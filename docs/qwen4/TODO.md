# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Mixed-format and ternary compression

**Broaden the decode-hit quality cohort.** Extend the
[two frozen punctuation hits](CPU_ADMISSION.md#fresh-natural-decode-hit-quality)
to a distinct task family with naturally routed content-token decode
hits. Freeze cases and BF16/GSQ-RCO references before grading the same
sidecar. Record per-case scores, selected route rows and successful packed
calls by stage under the 5 GiB Windows CPU cap.
[Dispatch proof and grading contract](CPU_ADMISSION.md#ptq1-grading-and-replay).

### Instruction study

The 18-run comparison awaits a qualified Harness Bench multi-file adapter
and audited solver/judge access. Keep `501c574c` as the frozen baseline,
use the pinned attention oracle and registered blinded scoring rule, and
count only faults that survive the starting suite as new coverage.

### CUDA qualification remains on hold

After approval, qualify PLE hash/history and one gate/convolution component
on the RTX 4090. Require exact integer state, matching CPU inputs, chunking,
reset, refusal and continuation, with measured transfers and peak VRAM.

### Metal encoder compile check

Use an Apple SDK host to run
`cargo clippy --locked --offline -p candle-core --features metal --lib -- -D unused-must-use`
against the separately reviewed Candle Metal encoder error-propagation patch.

---
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=queue CPU qualification after full slot binding
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=queue sealed quality scoring after exact GSQ-RCO CPU parity
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=close sealed scoring and leave the one-role ternary trial active
AI-edited: 2026-12-07 | agent=Codex/root | task=closeout | change=bound the next CPU compression gate to one routed role
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=advance from packed row proof to single-role package binding
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=advance from authenticated natural dispatch to bounded CPU quality
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=advance from the six known cases to fresh decode-hit quality
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=close targeted punctuation hits and queue broader decode coverage
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=queue independent route and dispatch accounting before broader quality grading
AI-edited: 2026-12-10 | agent=Codex/root | task=cleanup | change=scope native counter proof and preserve the Apple compile gate
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=close native counter proof and retain the fresh content-token cohort
