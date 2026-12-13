# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and proof.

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
