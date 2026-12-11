# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Mixed-format and ternary compression

**Find a fresh decode-miss control for expert 103.** Use the
[admitted expert-103 profile](CPU_ADMISSION.md#expert-103-sidecar-admission).

1. Keep `swallows` and `trout` as the fixed holdout candidates from the
   [copy screen](CPU_ADMISSION.md#expert-103-parent-screen). Freeze a
   separate control pool with short sentence repair and short-answer
   prompts, labels and pinned tokenizer IDs. Screen the GSQ-RCO parent at
   48 positions, five-token prefill chunks and a 5 GiB Windows CPU Job cap.
   Seal the first case with an exercised decode and zero expert-103
   selections as calibration. Exhaustion gives a separate no-go verdict.
2. Seal BF16 and GSQ-RCO reference captures before grading the sidecar.
   Require both holdout labels to pass on BF16. Bind calibration and holdout
   to the same source, executable, asset pins, profile and sidecar digest.
3. Align input position `p` with decision row `p - prompt_len + 1`.
   Match trace IDs and decision logit hashes to the scored captures.
   Require a packed call at each designated hit on identical token history,
   no packed decode calls on the miss, and no BF16-correct label regressions.
   Report logits against each reference only on shared histories. Retain
   peak Job memory, both exits and verified cleanup.
   [Dispatch and grading contract](CPU_ADMISSION.md#ptq1-grading-and-replay).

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
against the candidate containing the two encoder error propagations.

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
AI-edited: 2026-12-10 | agent=Codex/root | task=dropin | change=record content-token qualification criteria after local tooling acceptance
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record exhausted parent screen and retain the content-token gate
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=base the next content-token screen on measured non-content decode routes
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=prioritize a finite matched-continuation diagnostic before fresh grading
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=close the matched diagnostic and retain the qualified cohort entry gate
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=queue one bounded parent census before successor sidecar qualification
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=pin the successor pool and make census selection and replay criteria explicit
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=close the frozen census and queue expert-103 source authentication
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=close expert-103 authentication and admission and queue the fresh CPU cohort
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=state the bounded expert-103 screen, sealed controls and per-decision acceptance
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=close the copy screen and keep the two fixed hits while seeking a disjoint control
AI-edited: 2026-12-10 | agent=Codex/root | task=closeout | change=close the CPU routing diagnostic and retain the content-token gate
