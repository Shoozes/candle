# Qwen4 implementation queue

See [status](STATUS.md) for completed work. Keep F32 as the default.

## Next LTS gate. Verify the repaired observer on Qwen4

Use `workflow__qwen4_worker_copy` and the [Windows procedure](STATUS.md#reproduce-the-windows-check).
With fresh approval, admit one shared `dev-blocks` capture at 21,504 MiB
free or more. Pin the new profiler and reader. Require 23 matching CPU
hashes, exact answers, citations and both resets. Match calls, API and
device copies through drain and both release returns. Refuse late work,
drops, open lifetimes or forced cleanup. Verify independent Windows
coverage, normal EOF within 12 s and release within 15 s. Recheck formal
admission separately. No quiet windows, retries or shared timing credit.

Only use a valid profile to decide whether to enqueue GDN convolution
earlier. Measure scratch growth and tile use before changing expert storage.
Keep the [previous launches](STATUS.md#resident-prefill-on-the-4090) closed.

Use `workflow__qwen4_lts` for the [three-launch qualification](RESIDENT_CUDA.md#windows-single-worker-lts-check)
with new evidence directories. Never pool results across batches.

Keep the same 40-block GSQ-RCO profile, F32 KV, resident CUDA experts, 6,144
positions, 1,024-row chunks, 32 decisions and prefix reuse off. Recheck
source, binary, driver, inputs, desktop identities and CPU digests. Require
verified cancellation and exact fresh recovery for the tested build.
Each of three fresh launches must match all 12 answers, citations, 91 CPU
decision hashes and exact resets. Require clean GPU telemetry, median warm
TTFT at most 20 s, median native decode at least 30 tokens/s, peak Job at
most 20 GiB, free VRAM at least 2 GiB and release within 15 s. Report cold
TTFT separately. If clean runs miss the thresholds, profile before changing
the candidate. Hold the freeze on any failure.

## 1. Qualify resident timing and reduce remaining host transfers

Use `workflow__qwen4_cuda_prefill` with the
[resident BF16 profile](RESIDENT_CUDA.md#resident-bf16-ple-and-sparse-row-reads).
Test whether overlapping reads of known PLE rows with independent
layer work reduces the first-step stall. Measure new and repeated rows
separately, retain the first step in the rate and keep storage settings
unchanged. For prefill, split residual
combination and normalization from the wait after the expert join,
then separate QSA host staging from scoring. Screen one measured change
with ordered rounding, finite checks, traces and transactional rollback.

Require three clean alternating wins before promoting a repeatable speed
claim. Verify exact CPU decisions, answers, citations and reset across
all 12 frozen cases, targeting under 10 s warm first token and at least
30 tokens/s per case. Keep the 20 GiB Job, 2 GiB VRAM reserve, prefix
reuse off and separate authentication. Replay 32K and 64K before changing
defaults. Preserve failed timing screens at their original proof limits.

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

## Parked. Broaden decision-only and integrated review

The [decision-only closeout](RESIDENT_CUDA.md#decision-only-live-closeout)
completed one positive and one missing-fact HOLD on both arms. Preserve
all historical failures and the runtime pin. A broader live no-fit or
integrated mechanism/numeric study needs separate disjoint cases and
explicit approval.

## Blocked. Compile the Metal encoder fixes

The Apple SDK host is the missing prerequisite. Run
`cargo clippy --locked --offline -p candle-core --features metal --lib -- -D unused-must-use`
with both encoder error propagations present.

---
AI-edited: 2026-12-19T14:41:25-05:00 | agent=Codex/root | task=cleanup | change=order F32 timing before KV quality and consolidate independent work
AI-edited: 2026-12-19T17:29:41-05:00 | agent=Codex/root | task=resident-prefill-closeout | change=record exact six paired wins and 12-case boundary
AI-edited: 2026-12-19T18:42:29-05:00 | agent=Codex/root | task=cuda-dense-prefill | change=record profile, three timing wins and separate suite numerical proof
AI-edited: 2026-12-19T19:25:25-05:00 | agent=Codex/root | task=qwen4-joined-experts | change=record scoped transfer and parity proof
AI-edited: 2026-12-19T20:02:58-05:00 | agent=Codex/root | task=qwen4-residual-waits | change=record workspace reuse, packed PLE and exact replay
AI-edited: 2026-12-19T20:27:59-05:00 | agent=Codex/root | task=qwen4-attention-reuse | change=record exact GPU GDN/QSA input handoff and replay proof
AI-edited: 2026-12-19T21:18:25-05:00 | agent=Codex/root | task=qwen4-host-waits | change=retain Nsight attribution, grouped readback and exact RMS proof
AI-edited: 2026-12-20T01:18:56-05:00 | agent=Codex/root | task=resident-cuda-publication | change=scope verified CUDA progress, tighten GDN geometry and trim outstanding work
AI-edited: 2026-12-20T18:16:49Z | agent=Codex/root | task=manim-decision-live | change=record verified one-shot positive holdout and remaining gates
AI-edited: 2026-12-20T18:53:25Z | agent=Codex/root | task=steel-browser-hold-live | change=retain original citation failure and verify zero tool dispatch/reset
AI-edited: 2026-12-26T23:41:26-05:00 | agent=Codex/root | task=docs | change=require a pinned worker capture after the model-free repair
