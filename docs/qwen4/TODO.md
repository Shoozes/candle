# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and proof.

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
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=queue the screened IQ4_XS packed-dot candidate
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=close the IQ4_XS runtime gate
