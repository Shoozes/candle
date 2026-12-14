# Qwen4 implementation queue

See [STATUS.md](STATUS.md) for completed work and proof.

## 1. Decide F16 KV storage on CPU

Check the [existing run](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/continuation.log)
before launching anything. Require all 12 full-input answers and citations,
honest missing answers, exact reset and at least 10% lower 32K peak Job
memory under 8 GiB. Keep F32 as default and CUDA held. Bind any passing
option to a production CLI replay before adoption.

## 2. Measure daily question latency

Compare cold launch with reusing an authenticated model across questions.
Require fresh-session logits after each reset, no retained evidence from
the preceding question and peak Job memory under 8 GiB. Report median
time to first token and completion on the same document and code set.
If warm latency still exceeds ten seconds to first token, compare a smaller
local model against the same answer and citation standard.

## 3. Isolate expert setup cost

Separate allocation, packed construction and validation from reads on
the [real 32K workload](LONG_CONTEXT.md#measured-cpu-results). Advance
a change only with repeatable full-prompt savings, exact logits, routes,
rollback and reset within 8 GiB.

## Independent. Prepare the Candle instruction study

Harness Bench owns the adapter with [scripted proof at `550754d1`](D:/Compact_Evidence/harness-bench/runs/candle-multifile-adapter-20261211-01/summary.json).
Bind task `501c574c`, protected and writable paths, pinned attention oracle,
and blinded rubric. Verify live solver and judge access before opening
the 18 slots. Count only faults the starting suite misses.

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
AI-edited: 2026-12-13 | agent=Codex/root | task=cleanup | change=queue routed prefill profiling after AVX2 IQ4_XS
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=close routed prefill profiling and record its next gate
AI-edited: 2026-12-13 | agent=Codex/root | task=cleanup | change=pin the IQ2_S production qualification and replay gates
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=queue GSQ-RCO opt-in cache qualification after the IQ2_S closeout
AI-edited: 2026-12-13 | agent=Codex/root | task=review-recheck-cleanup | change=bound public GSQ-RCO cache admission and qualification
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=retire the qualified GSQ-RCO CPU cache batch
AI-edited: 2026-12-14 | agent=Codex/root | task=cleanup | change=order unresolved CPU qualification and latency tasks
AI-edited: 2026-12-14 | agent=Codex/root | task=closeout | change=retire 64K and retrieval gates
