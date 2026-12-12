# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and retained evidence.

## GGUF optimization

Use the [measured baseline](HYBRID.md#optimization-baseline). Work in order.

1. **Qualify decision-only projection on hybrid CUDA when authorized.**
   Bind the CUDA build to the [CPU candidate](HYBRID.md#decision-only-hybrid-candidate)
   and reuse both verified CPU stems only while the recorded sources match.
   Run the packed projection and PLE tests, then both bounded profiles
   and the frozen prompt. Use the [paired verifier](HYBRID.md#regression-contract) with
   `--require-output-projection` and the CPU expert cache off. For 480+32,
   require 32 head calls on 32 rows, 127 decoder chunks and unchanged
   shared and PLE dispatch. Check first and cumulative reset transfer
   totals against the table, sample VRAM and verify Job and device release.
   Keep all 512 forced rows, finite checks and rollback.
2. **Share gate/up uploads after projection parity.** Compare with the
   qualified projection build. In `gguf_hybrid.rs`, prove one input upload
   per pair and 167,444,480 fewer upload bytes per 480+32 pass. Keep both
   projections, ordered routing and PLE behavior unchanged. Keep routed
   experts on CPU.

For each change, keep the 5 GiB Job cap. Verify CPU first, then hybrid
RTX 4090 for affected paths. Match pinned ggml at 6 and 30 tokens and
the 512-position logits and ordered routes. Require exact 480+32 decision
logits, IDs, stop reason, reset and position-513 refusal. Compare repeated
prefill and decode timings separately before claiming a speedup.

## Q4-4: Released checkpoint and CPU/GPU profiles

### Instruction study

Harness Bench owns qualification of the writable multi-file adapter.
Resume the 18-run comparison after its retained isolation check shows
task-local writes and preserved protected source, and solver/judge access
is audited. Keep `501c574c` as the frozen baseline and use the pinned
attention oracle and blinded scoring rule. Count only faults that
survive the starting suite as new coverage.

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
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=retire the completed expert-103 CPU quality item
AI-edited: 2026-12-11 | agent=Codex/root | task=qwen4-hybrid | change=retire the verified hybrid GGUF and PLE gate
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=prioritize expert reuse measurements and generation transfers
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=advance measured expert reuse to a Q4_K_M CPU cache trial
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=retire the measured CPU cache trial and advance generation work
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=scope the remaining projection gate to hybrid CUDA
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=order hybrid generation and shared input checks against separate baselines
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=narrow decision-only qualification to fresh device runs and paired verification
