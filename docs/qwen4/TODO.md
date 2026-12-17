# Qwen4 implementation queue

See [status](STATUS.md) for completed work. Keep F32 as the default.

## 1. Check Q8_0 answer quality and time the resident CUDA path

Use `workflow__qwen4_long_context` for KV storage and
`workflow__qwen4_cuda_prefill` for the [pinned replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/kv-inputs.json).
Keep the 20 GiB CUDA Job, 2 GiB VRAM reserve, exact reset and verified
release. Keep F32 and 64-row prefill as the baseline.

1. Extend the [Q8_0 comparison](RESIDENT_CUDA.md#experimental-q8_0-kv)
   to 32K, 64K and both 128K questions in order. Compare answers,
   citations, abstentions and EOS against F32. Stop on any loss.
   Record peak memory separately from the allocation estimate.
2. Time [GPU routing and batched IQ](RESIDENT_CUDA.md#gpu-routing-and-batched-iq)
   at 1,024 rows with and without fusion on the same final binary.
   Compare against the forced-resident 64-row control. Require three
   clean alternating pairs on the code case and [all 12 questions](RESIDENT_CUDA.md#reproduce-the-comparison)
   with one authenticated load and no prefix reuse. Require exact F32
   decisions and resets, under 10 s to first token and at least 30
   tokens/s per case. Repeat 32K and 64K before changing defaults.
   Use the [same loader](RESIDENT_CUDA.md#iq-read-buffer-reuse) in both
   arms and time authentication separately from prefill.
3. Finish [direct readback](RESIDENT_CUDA.md#synchronized-direct-readback)
   separately. Its three pairs apply only to the original binaries.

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

After Q8_0 passes both 128K questions, check the 256K allocation and
streaming screen before running the [frozen pair](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/byte-frozen.json).
Verify the [8 GiB payload estimate](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/compact/decision.json),
correct citations near tokens 40,243 and 258,439, prefix accounting,
exact reset and release. Keep [external timings](RESIDENT_CUDA.md#native-128k-on-the-rtx-4090)
separate.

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
AI-edited: 2026-12-17T09:47:35-05:00 | agent=Codex/root | task=work | change=bind IQ buffer reuse and separate cold load timing
