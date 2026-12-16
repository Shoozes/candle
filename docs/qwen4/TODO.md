# Qwen4 implementation queue

See [status](STATUS.md) for completed work. Keep F32 as the default.

## 1. Reduce first-token latency on a fresh document

Open `workflow__qwen4_cuda_prefill`. Use [the F32 baseline](RESIDENT_CUDA.md#final-f32-controls-on-this-build)
and [the 12-case replay](RESIDENT_CUDA.md#reproduce-the-comparison). Keep
one authenticated load, all 40 expert layers resident and prefix reuse off.

1. Use [the buffer trial](RESIDENT_CUDA.md#residual-buffer-trial-at-d723c82c)
   to guide a 5,048-token `dev-blocks` trace. Apply [timing admission](RESIDENT_CUDA.md#timing-admission-for-fresh-prompts)
   to both builds in the next live Windows Job. Time host normalization, sigmoid and combine separately
   from blocking copies. Separate GPU work, waits
   and host copies for GDN and residual gates. Compare expert dispatch
   and attention. Screen one change at the largest measured cost.
2. Require three alternating uninstrumented prefill wins with identical
   decision logits, routes, host sigmoid rounding, rollback and reset.
   Stop if the win fails to repeat.
3. Recheck all 12 fresh inputs and the 32K and 64K controls. Verify
   memory and release under the 20 GiB Windows Job. Report progress toward
   a ten-second median to first token and sustain 30 tokens/s on code.

## 2. Improve short-answer accuracy

Freeze new arithmetic and coding cases. Grade [uncited integers](RESIDENT_CUDA.md#short-answer-controls)
separately from [single cited values](RESIDENT_CUDA.md#single-value-document-answers).
Keep raw answers, EOS and truncation. Separate operator errors from
formatting and greedy IDs from batch-size or tie effects. Require more
exact answers without losing correct values, citations or abstentions.

## 3. Check long-document recall before increasing context

Use [both F32 placements](RESIDENT_CUDA.md#streaming-packed-experts).
Freeze cited questions on both sides of 64K, including late distractors,
two-source answers and missing facts. Verify answers, source IDs, exact reset
and prefix hits. At 128K keep the 20 GiB Job and 2 GiB VRAM reserve.
Separate reads, staging and QSA time. Reject speed gains that lower scores.

Only then consider native 256K. Start with [Q8_0 blocks](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/byte-block.json)
and [frozen questions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/byte-frozen.json).
Verify wider group indices, CPU block bytes, CUDA attention parity and
the [8 GiB estimate](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/compact/decision.json)
before grading. Require correct citations near tokens 40,243 and 258,439
and exact reset. [External timing](RESIDENT_CUDA.md#native-128k-on-the-rtx-4090) is a separate result.

## 4. Finish F16 qualification through 64K

Repeat the [F16 controls](RESIDENT_CUDA.md#choosing-kv-precision) on the
current build. Check the 12 original and 13 cited-integer cases, 32K
and 64K against F16 CPU logits. Report F32 answer, citation and abstention
differences separately. Require exact reset and release, at least 10%
lower peak Job memory on paired 32K CPU runs under 8 GiB and continued
refusal above 64K after the 128K citation miss.

## 5. Measure CPU latency and isolate expert setup

Compare cold launch and one authenticated load on the same document and
code set under 8 GiB. Require fresh-session logits and isolated evidence
after reset. Report median first-token and completion times. If the warm
first token exceeds ten seconds, compare a smaller local model at the
same answer and citation standard.

On the [32K workload](LONG_CONTEXT.md#measured-cpu-results), separate
allocation, packed construction and validation from reads. Require repeatable
full-prompt savings with exact logits, routes, rollback and reset under 8 GiB.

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
AI-edited: 2026-12-15T22:59:18-05:00 | agent=Codex/root | task=work | change=bind Qwen4 timing evidence and separate numerical replay
