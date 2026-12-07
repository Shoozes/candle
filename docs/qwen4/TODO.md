# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Mixed-format and ternary compression

1. **Qualify one routed expert down-projection in ternary.** Pin the source
   tensor, conversion and activation format. Start with one packed CPU row
   and compare its bytes and dot product with an independent decoder. Require
   native packed dispatch and report the serialized and resident byte delta
   against that exact role. Keep the other weights fixed.
2. **Grade the single-role candidate on Windows CPU.** Freeze the exact
   candidate after calibration and replay the
   [sealed BF16 and mixed-format cohort](CPU_ADMISSION.md#sealed-short-answer-quality)
   under the same 5 GiB cap. Report successes by case, full file bytes and peak
   Job commit. Qualify recovery separately if an accepted BF16 case regresses.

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
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=queue CPU qualification after full slot binding
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=queue sealed quality scoring after exact GSQ-RCO CPU parity
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=close sealed scoring and leave the one-role ternary trial active
AI-edited: 2026-12-07 | agent=Codex/root | task=closeout | change=bound the next CPU compression gate to one routed role
