# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and proof.

## First. Attribute remaining GSQ-RCO CPU wall time

- **Outcome / owner:** The native Windows Candle worker produces a
  source-bound phase breakdown and one next candidate or a justified no-go.
- **Where:** Extend the existing test-only profile in
  `gguf_profile_tests.rs::routed_expert_reuse` around
  `gguf_prefix::State::forward_through`, `gguf_moe::Layer::forward_cached`
  and the generation/head boundaries.
- **Inputs:** Pin the current source, binary and frozen 480+32 CPU case.
  Keep eight Rayon threads, five-token prefill chunks, the expert cache off,
  the published loader, fused IQ3_S dispatch and the 5 GiB Job cap.
  The [completed loader screen](HYBRID.md#expert-read-stages-and-two-reader-screen)
  is retained evidence; its finer instrumentation and rejected candidates
  are not part of the published runtime.
- **How:** Separate attention/GDN, shared work, PLE/embedding,
  routing/mixers, head, state handling and capture/hash overhead.
  Reconcile exclusive wall-time buckets plus an explicit residual, reporting
  overlapping worker time separately. Freeze a bounded same-binary schedule:
  ordinary control, instrumented first/reset, ordinary control. Exclude
  compilation and report probe overhead, prefill and decode separately.
- **Done When:** Frozen decision logits, generated IDs, ordered routes and
  reset remain exact; the accounting reconciles within a declared error
  bound; instrumentation overhead and unassigned time are reported.
  End with one bounded candidate and its estimated saving or a measured
  no-go. Stop the diagnostic there; it does not require a speedup.

## After attribution. Qualify one selected optimization

Implement one candidate only after the diagnostic identifies sufficient
addressable cost. Preserve exact parity, reset and refusal behavior.
Require three clean alternating CPU wins, at least 5% lower median
generation time, and at most 3% Q4_K_M regression under 5 GiB before the
affected RTX 4090 replay. Compute the saving threshold from the matching
uninstrumented baseline; the retained 8.32-second target is not universal.
Keep candidates that miss the gate out of the published runtime.

## Independent. Prepare the Candle instruction study

Harness Bench owns the adapter. Its [scripted isolation and access proof](D:/Compact_Evidence/harness-bench/runs/candle-multifile-adapter-20261211-01/summary.json)
covers the local candidate at `550754d1`. Bind the exact Candle task,
protected and writable paths, pinned attention oracle, and blinded rubric
to `501c574c`. Verify live solver and judge provider/model access before
opening any of the 18 slots. Count only faults the starting suite misses.

## Blocked. Compile the Metal encoder fixes

The Apple SDK host is the missing prerequisite. Run
`cargo clippy --locked --offline -p candle-core --features metal --lib -- -D unused-must-use`
with both encoder error propagations present.

---
AI-edited: 2026-12-12T04:19:21-05:00 | agent=Codex/root | task=docs | change=record the qualified shared gate and up upload
AI-edited: 2026-12-12 | agent=Codex/root | task=qwen4-optimization | change=record placement and scheduling proof and queue packed IQ profiling
AI-edited: 2026-12-12 | agent=Codex/root | task=qwen4-optimization | change=record qualified IQ3_S quartet unpacking
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record fused IQ3_S qualification
AI-edited: 2026-12-13 | agent=Codex/root | task=cleanup | change=bound the next GSQ-RCO CPU profiling and acceptance pass
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record GSQ-RCO packed expert loading measurements
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record GSQ-RCO expert read attribution and screen
AI-edited: 2026-12-13 | agent=ChatGPT/root | task=review-recheck-cleanup | change=separate attribution completion from optimization acceptance and include probe overhead
