# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and proof.

## First. Reprofile GSQ-RCO after the IQ3_S speedup

Use the same frozen 480+32 input with the cache off. Compare remaining
IQ2_S dot time with expert reads and setup before selecting another
change. Advance one measured bottleneck only. Require bit-exact ggml
rows and the 512-position digest, exact reset, three alternating CPU
wins with at least 5% median improvement under 5 GiB, and at most 3%
Q4_K_M regression before replaying on the 4090.
See the [fused IQ3_S qualification](HYBRID.md#gsq-rco-codec-timing-and-fused-iq3_s-on-windows).

## Next. Prepare the Candle instruction study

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
