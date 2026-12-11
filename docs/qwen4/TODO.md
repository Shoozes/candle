# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Mixed-format and ternary compression

1. **Authenticate the layer-39 BF16 source matrix for expert 103.** Reuse
   the [retained census](CPU_ADMISSION.md#successor-census-result) and
   the local shard `model-00031-of-00033.safetensors` at the pinned BF16
   revision. Verify the shard and tensor index, then bind expert 103's
   range in `model.language_model.layers.39.mlp.experts.down_proj` and the
   corresponding GSQ-RCO parent slice. Done when one receipt binds the
   source revision, shard digest, tensor extent, expert range and matrix
   digest, and the parent slice digest. Use the retained traces for
   coverage. This step requires no additional model run.
2. **Qualify a fresh cohort for the authenticated expert.** Admit its own
   sidecar identity while preserving expert 90's historical profile.
   Freeze at least two natural content-token hits and a decode miss
   from fresh cases before BF16 and sidecar grading. Require the BF16
   holdout labels to pass. Align input position `p` with decision row
   `p - prompt_len + 1` and require a successful packed call at each
   designated decision. Report scores and logits on matching histories.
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
AI-edited: 2026-12-10 | agent=Codex/root | task=closeout | change=close the CPU routing diagnostic and retain the content-token gate
