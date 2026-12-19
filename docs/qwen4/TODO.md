# Qwen4 implementation queue

See [status](STATUS.md) for completed work. Keep F32 as the default.

## 1. Profile and reduce the remaining warm CUDA prefill time

Use `workflow__qwen4_cuda_prefill` and the
[verified 1,024-row F32 control](RESIDENT_CUDA.md#clean-1024-row-timing-after-iq-buffer-reuse).
Bind the same runtime and frozen 5,048-token code case. Attribute the
remaining 18.6 s to kernel, transfer and host wait time; select one
measured bottleneck. Keep the 20 GiB Job, 2 GiB VRAM reserve, prefix reuse
off and exact CPU decision/reset checks. Require three clean alternating
wins before the 12-case replay. Target under 10 s warm first-token time
and at least 30 tokens/s per case. Report cold latency separately; the
[cold authentication profile](D:/Compact_Evidence/candle/runs/qwen4-cold-profile-20261217-0456/receipt.json)
already exceeds ten seconds. Preserve its integrity checks.
Repeat 32K and 64K before changing defaults. If a screen loses, retain
the measurements and select the next measured bottleneck.

## 2. Qualify Q8_0 KV answer quality

Use `workflow__qwen4_long_context` and the
[pinned replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/kv-inputs.json).
Extend the [Q8_0 comparison](RESIDENT_CUDA.md#experimental-q8_0-kv)
to 32K, 64K and both 128K questions in order. Compare answers, citations,
abstentions and EOS against F32. Stop on any loss. Require exact reset
within each precision, verified release and peak memory separately from the
allocation estimate. Keep F32 as the default.

## 3. Improve short-answer accuracy

Freeze new arithmetic and coding cases. Grade [uncited integers](RESIDENT_CUDA.md#short-answer-controls)
separately from [single cited values](RESIDENT_CUDA.md#single-value-document-answers).
Keep raw answers, EOS and truncation. Separate operator errors from
formatting and greedy IDs from batch-size or tie effects. Require more
exact answers without losing correct values, citations or abstentions.

## 4. Check long-document recall before increasing context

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

## 5. Finish F16 qualification through 64K

Repeat the [F16 controls](RESIDENT_CUDA.md#choosing-kv-precision) on the
current build. Check the 12 original and 13 cited-integer cases, 32K
and 64K against F16 CPU logits. Report F32 answer, citation and abstention
differences separately. Require exact reset and release, at least 10%
lower peak Job memory on paired 32K CPU runs under 8 GiB and continued
refusal above 64K after the 128K citation miss.

## 6. Measure CPU latency and isolate expert setup

Compare cold launch and one authenticated load on the same document and
code set under 8 GiB. Require fresh-session logits and isolated evidence
after reset. Report median first-token and completion times. If the warm
first token exceeds ten seconds, compare a smaller local model at the
same answer and citation standard.

On the [32K workload](LONG_CONTEXT.md#measured-cpu-results), separate
allocation, packed construction and validation from reads. Require repeatable
full-prompt savings with exact logits, routes, rollback and reset under 8 GiB.

## Blocked. Compile the Metal encoder fixes

The Apple SDK host is the missing prerequisite. Run
`cargo clippy --locked --offline -p candle-core --features metal --lib -- -D unused-must-use`
with both encoder error propagations present.

---
AI-edited: 2026-12-19T14:41:25-05:00 | agent=Codex/root | task=cleanup | change=order F32 timing before KV quality and consolidate independent work
AI-edited: 2026-12-19T17:29:41-05:00 | agent=Codex/root | task=resident-prefill-closeout | change=record exact six paired wins and 12-case boundary
