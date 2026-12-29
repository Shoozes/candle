# Qwen4 maintenance queue

**Candle is in maintenance mode.** Resume for a reproducible regression,
a concrete consumer need or an explicitly selected qualification task.
Keep F32 as the default. See [status](STATUS.md) for the verified scope.
The items below are deferred. No capture, retry or HAGS change is scheduled.

## First. Qualify worker copy timing on Windows

**LTS remains blocked at 0/3.** The [isolated upload](STATUS.md#isolating-one-upload)
lacked worker running timestamps, a positive copy counter and a tight
start bound. The prior capture is closed.

### Next. Diagnose DMA callback rejection offline

Use `workflow__qwen4_dma_observer` and `workflow__qwen4_hags_controller`.
Preserve the [spent HAGS-on attempt](STATUS.md#hags-on-checkpoint-refusal),
its raw files and the frozen pair. The CUDA worker never started.

1. Extend the diagnostic observer's inert tests with mixed queue,
   interrupt and DMA traffic. Distinguish wrong version, length, handle
   and ordering failures using bounded counts by event and reason.
   Retain no raw addresses. Test a zero secondary alias on event 175
   as a hypothesis. Keep unknown packets and malformed input fatal.
2. Verify a valid prefix and complete drain. Show each malformed case
   preserves its first failure through cleanup and blocks dispatch.
   Keep the original reader strict and prove the old refusal stands.
3. Review any replacement observer and controller offline, then freeze
   new identities before seeking a separate capture approval. No reuse
   of the spent slot, settings changes, HAGS-off test or LTS launches.

### Require an independent execution witness

For the RTX 4090, driver 621.47 and WDDM 3.2, require a vendor-supported
mapping from a CUDA copy to Windows GPU timestamps through the last
transfer. See the [hardware scheduler gap](STATUS.md#where-windows-copy-timing-stops-under-hags).

1. Bind a single asynchronous copy to the worker PID and creation time,
   GPU UUID, session LUID, node, context, queue lifetime and packet.
   Require a positive worker copy counter and independent running
   timestamps that enclose CUPTI under full clock uncertainty.
2. Replay hardware scheduling through [the receiver](../../tools/qwen4/paired_copy.py).
   A software-scheduled packet match alone earns no execution credit.
   Reject missing switches, insufficient clock precision, ambiguous
   handles, foreign controls and incomplete drain. Keep prior failures
   intact. Run `test_dma_copy`, `test_paired_copy`, `test_cuda_copy`,
   `test_cupti_worker`, `test_wddm_clock` and `test_wddm_timing` offline.

One valid match opens a separate coverage review. Require complete
worker compute/3D and copy evidence through cleanup before LTS.

### Later. Run the frozen series only after approval

Bind a fresh eager plan to the adapter, assets, verifier, NVML image and
current Windows process and parent identities. Verify signatures, hashes
and creation times. Require at least 22 GiB available physical memory,
21,504 MiB free VRAM, 15 seconds at or below 15% GPU utilization and no
foreign execution. Keep the [Playwright pair](STATUS.md#reproduce-the-windows-check)
and lower admission floor exclusive to shared v3 diagnostics.

Use `workflow__qwen4_lts` for the [single-worker checks](RESIDENT_CUDA.md#windows-single-worker-lts-check).
Verify acknowledged cancellation and exact recovery before three fresh
launches. Use 40-block GSQ-RCO, F32 KV, resident CUDA experts, 6,144
positions, 1,024-row chunks, 32 decisions, graph replay off and prefix
reuse off. Recheck input and CPU digests for each launch.

Each launch must match all 12 answers, citations, 91 CPU decision hashes
and exact resets. Require median warm TTFT at most 20 s, median native
decode at least 30 tokens/s, peak Job at most 20 GiB, at least 2 GiB
free VRAM throughout and [worker release](STATUS.md#worker-memory-release)
within 15 s. Require device free memory above the prelaunch level minus
1,024 MiB within the same deadline. Report cold TTFT separately. A new
GPU process or unrelated engine activity excludes timing. Stop on the
first failure. Never retry, coordinate a quiet window or pool results.

Profile a clean miss before changing the candidate. Measure scratch
growth and tile use before changing expert storage. Keep the sub-10 s
promotion target and ternary research separate.

After runtime and provider qualification, test one disposable task with
a real tool result, an independently verified patch and a missing-evidence
control that leaves inputs unchanged. Measure time to acceptance.

## 1. Qualify resident timing and reduce remaining host transfers

Keep [one-row graph replay](STATUS.md#one-row-expert-graph) opt-in.
Use `workflow__qwen4_cuda_experts` for the implementation and
`workflow__qwen4_lts` for worker checks. On a separately approved
comparison, measure the same first-decision-to-EOS interval for eager
and graph execution. Resolve the gap between the per-step millisecond
timers and the event clock by measuring logit hashing and request events
separately. Keep the first step, setup, reset and total latency visible.
Require exact CPU decisions, routing, citations, reset, cancellation,
fresh recovery and release before considering a default change.
Reject regressions in correctness or total latency.

Measure PLE row overlap separately for new and repeated rows. For prefill, use
`workflow__qwen4_cuda_prefill` with the
[resident BF16 profile](RESIDENT_CUDA.md#resident-bf16-ple-and-sparse-row-reads).
Separate residual combination and normalization from expert join waits,
then QSA host staging from scoring. Preserve ordered rounding, trace
coverage, transactional rollback and storage settings.

Require three clean alternating wins before promoting a repeatable speed
claim. Verify exact CPU decisions, answers, citations and reset across
all 12 frozen cases, targeting under 10 s warm first token and at least
30 tokens/s per case. Keep the 20 GiB Job, 2 GiB VRAM reserve, prefix
reuse off and separate authentication. Replay 32K and 64K before changing
defaults. Preserve failed timing screens at their original proof limits.

## 2. Qualify Q8_0 KV answer quality

**Blocked on replay inputs.** Recover `kv-inputs.json` from
`qwen4-cuda-bf2e00b0-20261216-01` and verify its original pins. The
recorded path is unavailable. Keep this separate from F32 LTS.

Use `workflow__qwen4_long_context` to extend the
[Q8_0 comparison](RESIDENT_CUDA.md#experimental-q8_0-kv)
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

---
AI-edited: 2026-12-27T00:07:37-05:00 | agent=Codex/root | task=docs | change=keep worker proof open after admission refusal

---
AI-edited: 2026-12-27T00:27:13-05:00 | agent=Codex/root | task=docs | change=require live verification of shared checkpoint reader

---
AI-edited: 2026-12-27T00:34:13-05:00 | agent=Codex/root | task=docs | change=move desktop identity review next to plan sealing

---
AI-edited: 2026-12-27T00:39:01-05:00 | agent=Codex/root | task=docs | change=track transient process identification at refusal

---
AI-edited: 2026-12-27T00:49:04-05:00 | agent=Codex/root | task=docs | change=queue review of transient Chromium pairs for shared diagnostics only

---
AI-edited: 2026-12-27T01:04:31-05:00 | agent=Codex/root | task=docs | change=queue offline upload reconciliation and preserve formal admission

---
AI-edited: 2026-12-27T01:51:11-05:00 | agent=Codex/root | task=docs | change=close offline accounting and retain the formal timing gate

---
AI-edited: 2026-12-27T02:04:59-05:00 | agent=Codex/root | task=docs | change=keep the incomplete formal attempt closed and require fresh qualification

---
AI-edited: 2026-12-27T08:00:05-05:00 | agent=Codex/root | task=docs | change=require separate worker and device evidence for fresh LTS launches

---
AI-edited: 2026-12-27T08:36:37-05:00 | agent=Codex/root | task=docs | change=prioritize a one-row expert graph screen with unchanged LTS rules

---
AI-edited: 2026-12-27T10:35:10-05:00 | agent=Codex/root | task=docs | change=queue a separate timing comparison without changing the LTS gate

---
AI-edited: 2026-12-27T19:28:05-05:00 | agent=Codex/root | task=docs | change=require observed copy execution for the frozen eager timing plan

---
AI-edited: 2026-12-28T00:22:22-05:00 | agent=Codex/root | task=docs | change=require new evidence for worker copy execution before further runs

---
AI-edited: 2026-12-28T12:58:02-05:00 | agent=Codex/root | task=docs | change=prioritize a vendor sample with worker-specific copy execution

---
AI-edited: 2026-12-28T21:34:49-05:00 | agent=Codex/root | task=work | change=require vendor CUDA queue mapping and proof of log coverage through drain

---
AI-edited: 2026-12-29T15:57:44Z | agent=Codex/root | task=closeout | change=retain the offline callback investigation as the next maintenance task
