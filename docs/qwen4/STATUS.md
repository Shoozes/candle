# Qwen4-35B-A3B status

## Current boundary

**Maintenance mode.** The pinned CPU and CUDA paths remain available
for local use. The [last HAGS-on attempt](#hags-on-checkpoint-refusal)
stopped before CUDA dispatch. The [next task](TODO.md#next-diagnose-dma-callback-rejection-offline)
uses offline fixtures only. No capture or setting change is pending.

**Formal LTS on hold (0/3 eligible launches).** [Three launches](#resident-prefill-on-the-4090)
matched 36/36 answers, citations and resets. Concurrent work excluded
timing despite passing medians. The [shared CUPTI capture](#windows-timing-evidence)
matched 23 CPU decisions and both resets through normal shutdown. All
41,913 device copies reconciled offline, including 9,600 bytes of layout
metadata per request. The [opt-in graph diagnostic](#one-row-expert-graph)
matched both resets and 23 CPU decisions with 31.06 native tokens/s on
warm dev-blocks. [Formal timing](TODO.md) remains unqualified.
[Q8_0 KV](RESIDENT_CUDA.md#experimental-q8_0-kv) remains separate.
The [IQ read-buffer reuse](RESIDENT_CUDA.md#iq-read-buffer-reuse) is published
at `0fe5d267`; its retained proof established copy elimination and parity.
Repeatable loading speed remains unproven.
The [clean resident F32 timing screen](RESIDENT_CUDA.md#clean-1024-row-timing-after-iq-buffer-reuse)
on the 4090 passed three alternating pairs each for combined routing,
batched IQ and fusion (42.8% prefill reduction) and for fusion alone
(9.9%). The same binary matched all 91 CPU decisions, citations and
resets on 12 cases. Median suite prefill was 18.222 s and decode
33.33 tokens/s. Ten of 12 cases reached 30 tokens/s. The ten-second
first-token target remains open. Keep these options opt-in.
The [local dense-tile candidate](RESIDENT_CUDA.md#tiled-packed-dense-projections)
won three additional clean pairs by a 7.8% median prefill reduction and
preserved all 91 CPU decisions and resets across 12 cases. Concurrent
GPU activity invalidated its suite timing.
The [joined expert candidate](RESIDENT_CUDA.md#joined-routed-and-shared-experts)
eliminated 3.32 GB of logical transfers per code pass with exact results.
The suite reproduced all 91 decision hashes and 12 exact resets. The timing guard rejected the suite (concurrent GPU process). The performance goals remain open.
The [residual and PLE candidate](RESIDENT_CUDA.md#residual-workspace-handoff-and-compact-ple-samples)
eliminated 1.691 GB of additional upload payload per code pass.
It matched all 91 CPU decision hashes and 12 resets.
Clean pair count is 1. The ten-second and every-case decode targets remain open.
The [GDN and QSA workspace candidate](RESIDENT_CUDA.md#gdn-and-qsa-input-workspace-reuse)
removed 2.848 GB of additional logical upload payload per code pass.
All 91 CPU decision hashes and 12 resets matched.
One reversed clean pair measured 18.036/17.912 s prefill, with flat warm
replay. The under-ten-second and every-case decode targets remain open.
The [grouped readback and normalization candidate](RESIDENT_CUDA.md#grouped-qsa-readback-and-host-rms-normalization)
avoids 600 QSA projection-local readbacks per code pass with unchanged
logical transfer payload, and uses direct ordered host RMS on that route.
All 91 CPU decision hashes and 12 resets matched. The clean suite median
prefill was 16.337 s and median decode 32.60 tokens/s (10/12 reached 30).
One clean reversed code pair showed 5.7% lower prefill. Repeatable timing
and the under-ten-second and every-case decode targets remain open.
The [sparse repair and overlapping QSA candidate](RESIDENT_CUDA.md#parallel-sparse-repair-and-overlapped-qsa-gates)
matched all 91 CPU decisions, citations and 12 exact resets. Its one clean
code pair showed 8.3% lower prefill, with unchanged logical transfer bytes.
The two remaining pairs and the 12-case suite timing were rejected for
concurrent GPU activity. Observed suite prefill median was 15.923 s and
decode 30.56 tokens/s. The under-ten-second and every-case decode goals
remain open.
The [resident QSA output candidate](RESIDENT_CUDA.md#device-resident-gated-qsa-output-projection)
eliminated 829.5 MB of net readback per code pass and 9.51 GB across the
12 first passes. All 91 decision hashes, citations and resets matched.
Concurrent GPU activity rejected both paired and suite timing. The
observed suite median prefill was 17.430 s and median decode 29.63
tokens/s. Keep speed promotion pending and the CUDA options opt-in.
The [resident GDN candidate](RESIDENT_CUDA.md#device-resident-gdn-scan-and-gated-output-projection)
removed 2.49 GB of net readback per code pass and 28.54 GB across the
12 first passes. All 91 decisions, citations and resets were exact.
Its clean candidate code arm measured 14.667 s warm replay and 32.82
tokens/s decode. The baseline and suite timing were rejected for
concurrent GenEye/Chrome processes. The under-ten-second and every-case
decode targets remain open. A focused follow-up rejects invalid GDN head
widths that cross token rows while retaining the exact valid fixture results.

The local [request context diagnostic](RESIDENT_CUDA.md#request-context-diagnostic)
has a CUDA-enabled build and model-free refusal proof. A separate Symbio
Code benchmark verified two isolated, accepted results per resident pair,
cutting median completion from 139.60 to 114.31 s with cleanup verified.
Its trace-only build and product trial have separate identities. The
benchmark is closed. The local replay build has live numerical and
timing proof with tracing disabled.

The [native JSON final-response gate](RESIDENT_CUDA.md#final-response-completion-budget)
recorded four exact resets and final refusals on the first two `cc27fceb0`
trials. The next staged trial refused at the mechanism stage before tool
selection, with three exact resets. The [decision-only and separate reference
proof](RESIDENT_CUDA.md#separate-decision-only-tool-selection-and-mechanism-analysis)
passed native replay. The decision-only live trial refused before tool
dispatch on the seed-first gate. The [host seed/support-span candidate](RESIDENT_CUDA.md#host-seed-delivery-and-supporting-citation-spans)
passed exact model-free replay, including correct HOLDs. The frozen Manim
positive decision-only holdout then passed both Luna and `cc27fceb0` once,
with exact source spans, Tool Easy difference of 4 frames, real EOS at
16/55 decisions, exact reset and verified GPU cleanup. [Live proof](C:/Compact_Evidence/GenAce/runs/night-shift-host-seed-span-live-20261220/live-receipt.json).
The fresh Steel Browser negative holdout identified the exact missing fact
and dispatched zero tools on both arms, with strict JSON and exact reset at
15/50 Qwen4 decisions. Both frozen grades failed on the cited example span
omitting the return of `totalDuration`. [Failure proof](D:/Compact_Evidence/GenAce/runs/night-shift-negative-hold-stubs-20261220/live-receipt.json).
The disjoint Midscene missing-fact HOLD passed both arms once with exact
source support, correct missing `usage.completion_tokens`, zero tool calls,
real EOS at 15/50 Qwen4 decisions, exact reset and GPU cleanup. The
[decision-only closeout](RESIDENT_CUDA.md#decision-only-live-closeout) binds
both accepted cases and preserves Steel Browser and earlier failures. The
qualified decision-only lane is parked. Live no-fit and full integrated
mechanism/numeric review remain unqualified. The runtime stays pinned.

For GSQ-RCO on Windows, use the [native CLI and launcher](RESIDENT_CUDA.md).
CPU is the default. With `--device auto`, the available VRAM determines
whether Candle uses CPU, shared GPU projections or additionally places
some or all packed expert layers on CUDA. Select `--gguf-long` for
64-token chunks and up to 131,072 positions including the answer budget.
Exact prompt reuse is optional within one trusted request stream.
For partial CUDA residency, add [expert streaming](RESIDENT_CUDA.md#streaming-packed-experts)
to run the remaining packed projections on the GPU. Use F32 KV by default.
The [F16 option](RESIDENT_CUDA.md#choosing-kv-precision) saves memory
through 64K but changes logits. A 128K trial missed a citation.
For a document question with one integer answer, use
[`--document-integer`](RESIDENT_CUDA.md#ask-for-a-single-cited-integer).
The [integer option](RESIDENT_CUDA.md#native-option-verification) preserves the
ordinary prompts. The option requests a cited result or `UNKNOWN` and
uses a 32-token default. Inspect the raw answer and stop reason.

See the [native RTX 4090 results](RESIDENT_CUDA.md#native-results-on-the-rtx-4090)
for routing, decision logits, resets, long contexts, partial placement,
answer quality and latency. The original 12 document cases and the
32K and 64K prompts have separate CPU references. At 128K both the
[CPU split](RESIDENT_CUDA.md#native-128k-on-the-rtx-4090) and
[streamed run](RESIDENT_CUDA.md#streaming-packed-experts) used F32 KV,
kept 32 expert layers resident and matched all 21 decisions, answers
and citations. Both runs reproduced their outputs after reset. There is no independent CPU
oracle at that length. A fresh document still takes minutes. Use the
smallest context that fits and reuse unchanged documents for follow-ups.

See [GSQ-RCO long-context CPU](LONG_CONTEXT.md) for the separate 8 GiB
profile, document questions, memory limits and measured Windows results.
The 512-position GPU qualification below has its own execution boundary.

The [Windows CPU and hybrid RTX 4090 profile](HYBRID.md) runs the two
authenticated GGUF formats through 40 text blocks. Q4_K_M and GSQ-RCO
each matched their own CPU logits and ordered routes across 512 positions.
Both generated 32 tokens from a 480-token prompt with exact reset.
CUDA handles shared projections, the output head, PLE hashing and short
convolution. Routed experts and session caches stay on CPU.
[Local qualification](D:/Compact_Evidence/candle/runs/qwen4-hybrid-20261211/verification.json).

The [decision-only projection](HYBRID.md#decision-only-hybrid-candidate)
at `3f05d669` passed on the RTX 4090 for both GGUFs. Each 480+32 run
matched the clean CPU logits and generated IDs exactly, projected 32 rows
per pass, reset exactly and released VRAM. Full traces retain all 512 rows.
The [1 GiB Q4_K_M expert cache](HYBRID.md#q4_k_m-cpu-expert-cache)
is opt-in and was off for both paired runs.
[RTX 4090 qualification](D:/Compact_Evidence/candle/runs/qwen4-decision-projection-4090-3f05d669-20261212/verification.json).

[Repeated timing](HYBRID.md#repeated-cpu-and-hybrid-timing) records three
paired observations per GGUF at `3f05d669` with the expert cache off.

The local [shared gate/up candidate](HYBRID.md#shared-gateup-input-upload)
saved 167,444,480 upload bytes per 480+32 pass for each GGUF on the RTX
4090. It preserved exact logits and ordered routes, reset and released
its Jobs and device allocations. [Candidate proof](D:/Compact_Evidence/candle/runs/qwen4-gate-up-3f05d669-20261212/verification.json).

On Windows CPU, the pinned GSQ-RCO split runs all 40 text blocks with
seven imported IQ formats. Candle authenticated 882 required tensor slots
and checked 30 MTP spans. The qualified run measured 2.22 GiB peak working
set and matched pinned ggml logits and routing. See
[current CPU admission and measured results](CPU_ADMISSION.md#bounded-windows-cpu-qualification).

Selected on 2026-12-04. Source work starts at Candle
`4ceed120d82f6b1334099e3cfc1e5bb80abe9dda` and the checkpoint revision in
[sources.lock.json](sources.lock.json). Qwen4 has its own model namespace under
the existing Qwen overlay. The CPU PLE layer, gated residual, routed/shared
MoE, Gated DeltaNet and QSA indexer have synthetic FP32 and BF16 fixture
proof. Local Q4-3 integrates those components into a four-layer text graph
and qualifies native Rust prompt IDs separately against the released tokenizer.
Released BF16 CPU qualification covers one Gated DeltaNet layer and one
layer each of routed/shared MoE and indexed attention. The released layer-39
shared-expert branch has mixed BF16 and packed Q8_0 CPU proof. The released
Safetensors checkpoint matches all six publisher top tokens on Windows
BF16 CPU for both `5+1` and `3+2+1`. The bounded BF16 prompt path
and persisted layers 38 and 39 shared-down path passed their Windows CPU
profiles. [Persisted Q8 qualification](#persisted-layers-38-and-39-shared-down-on-windows-cpu).
The released Q4_K_M Windows CPU prefix through zero-based block 7 shipped
at `3880cc39`. The six-token replay matched pinned ggml on `6`, `5+1`, and
`3+2+1`. [Published GGUF qualification](#released-gguf-layers-47-on-windows-cpu).
The authenticated Windows CPU decoder published at `501c574c` reaches
block 39 with the
same three schedules. It preserves zero-read context refusal and exact
rollback, continuation and reset in the 40-block prefix.
[Decoder proof and source scope](#integrated-gguf-decoder-and-ple).
The isolated [layer-11 QSA proof](#released-qsa-selection-limit) also
matched ggml selection membership and decode output through 2,052 tokens.
The published Q4_K_M CPU text path supports bounded prompt generation
through the qwen4 example. [Text qualification](#bounded-gguf-cpu-prompt-to-answer).
The earlier [Q4_K_M CPU context profile](#windows-cpu-gguf-context-profile) reaches
256 positions on the tested host. The separate
[GSQ-RCO parity profile](CPU_ADMISSION.md#bounded-windows-cpu-qualification)
uses a 32-position limit. The 48-position GSQ-RCO and PTQ1_0 sidecar runs
cover the [targeted decode quality cases](CPU_ADMISSION.md#fresh-natural-decode-hit-quality).
The [PTQ1_0 grading contract](CPU_ADMISSION.md#ptq1-grading-and-replay)
requires successful packed calls for selected rows in each stage of a
fresh capture and excludes protocol and reserved IDs from content screening.
The [expert-90 diagnostic](CPU_ADMISSION.md#matched-lexical-continuations)
closed with six period selections across 43 decode rows. The
[successor census](CPU_ADMISSION.md#successor-census-result) found zero
candidates with both continuation families in its 35-expert BF16 pool.
The [expert-103 sidecar](CPU_ADMISSION.md#expert-103-sidecar-admission)
has authenticated source bytes, deterministic export, and scoped Windows
CPU quality proof. With BF16 and GSQ-RCO sealed first, it preserved both
fixed holdout labels and made all seven designated packed calls on shared
token histories. The calibration control exercised eight cached decode
steps with zero packed decode calls. [Sealed CPU results](CPU_ADMISSION.md#expert-103-sealed-cpu-quality).
BF16, persisted Q8 and PTQ1_0 sidecars retain their CPU scope. The
separate Metal encoder compile check needs an Apple SDK host. [Local proof](D:/Compact_Evidence/candle/runs/qwen4-proof-repair-075eae8c-20261211/verification.json)

## Dev-blocks decode diagnosis

Offline replay
matched all 16 CPU decisions, citations and exact reset in seven retained
captures of the same worker, prompt and flags. The shared worker took
736 ms for 15 native steps (20.38 tokens/s). At 30 tokens/s the budget is
500 ms. Even omitting the entire 64 ms first step leaves 672 ms. Reset
replay took 626 ms. The separate first-decision-to-EOS clock read 755.241 ms.

Windows scheduled other processes on the worker's engine for 42.3 ms in
a 498 ms interval inside decode and 83.6 ms in a 997 ms interval enclosing
it. These measurements establish overlap. They cannot price preemption,
host contention or the cost of a clean run. All timing exclusions stand.

The matched traces
agree on 9,195 copies per decode. Device copies took 16.4 ms in CUPTI and
15.5 ms in Nsight. The faster Nsight trace spent 162.0 ms in device work,
172.5 ms inside CUDA calls without concurrent traced device work and
150.2 ms outside both. Those intervals belong to the profiled request.
The 20.38 tokens/s run had no kernel profiler.

The largest launch cost without concurrent GPU work was in the joined
experts. Each of 600 visits issued 14 kernels and a status clear before
uploading the scale and launching the final join. This repeated prefix
accounted for 30.5 ms in launch calls without concurrent traced GPU work
and 33.4 ms on reset. The [graph diagnostic](#one-row-expert-graph)
tests this boundary.

## One-row expert graph

One shared-desktop diagnostic
on the 4090 used build `eca8662e` at `1aa0c378` plus the recorded source
delta. Add `--gguf-expert-graph` to the resident GSQ-RCO CUDA command
with device routing and batched IQ, F32 KV, at most 6,144 positions and
prefix reuse off. The default stays eager. The launcher restricts the
option to the unprofiled shared dev-blocks diagnostic. LTS is unchanged.

Each layer primes private, fixed-size scratch on its first row, captures
on the second, then replays on the same thread and stream. The graph
includes routing, ordered IQ work, the status clear and shared Q8 down.
Input and scale uploads, final join and readback stay outside. Wider
batches use separate scratch. A new session invalidates the binding.
Reset within a session retains only reusable execution state. Failed
graph work stops the request without an eager fallback.

Independent readback
matched all 7 + 16 CPU logit hashes, answers, citations and exact reset
replays. Both requests started at position zero. The dev-layout primer
included 40 captures (4.628 ms total setup) and first launches. Each warm
dev-blocks pass used 600 graph replays. The logical CUDA counters matched
eager execution. The two shared runs
include the first step and measure different desktop activity.

| Dev-blocks metric | Retained eager | Graph |
|---|---:|---:|
| Warm first token | 17.99 s | 16.13 s |
| First step + remaining 14 | 64 + 672 ms | 46 + 437 ms |
| Native decode | 20.38 tokens/s | 31.06 tokens/s |
| First decision to EOS | 755.241 ms | 500.856 ms |
| Event rate | 19.86 tokens/s | 29.95 tokens/s |
| Reset decode | 626 ms | 473 ms |
| Worker peak dedicated memory | 14,812 MiB | 14,944 MiB |
| Launch record to Job end, both requests and resets | 101.856 s | 93.319 s |

Native step timers truncate to milliseconds and pause for logit hashing.
The event interval includes hashing and exceeded the 500 ms budget by
0.856 ms. No step was dropped. Peak Job use was 15.64 GiB, minimum free
VRAM 7,577 MiB. The worker exited normally and its dedicated allocation
disappeared within 386 ms. The device returned to 22,521 MiB free.
Foreign work ran on the same engine, with unresolved scheduler intervals.
No clean timing or repeatable speedup claim. Cancellation was exercised
with an inert worker and capture abort with synthetic CUDA work. Live
cancellation of this build remains unqualified.

## Windows timing evidence

### Copy queue timing on the 4090

The [paired control](RESIDENT_CUDA.md#windows-copy-queue-control) recorded
8,194 timestamp pairs on the Direct3D queue. The CUDA worker's 8,194
CUPTI copy intervals had no independent Windows execution matches.
Of those, 6,848 fell between observed Direct3D runs, including 6,836
inside gaps in the same scheduler record. A missing trace tail cannot
explain that gap. A fence can bound waiting but cannot time a transfer.

A separate model-free control synchronized the CUDA stream before a
normal CUPTI flush. All 8,194 copies arrived before release with zero
drops. The [offline receiver](../../tools/qwen4/cuda_copy.py) compares
the complete reports in JSON form so process and engine pairs survive
the round trip. The original refusal stands. Replay found zero independent
Windows matches and no activity on any of the worker's six copy counters.
Formal LTS remains at **0/3**.

The first upload in that control took 314,561 ns on the CUDA clock.
Only one Windows packet enclosed the full transfer, yet a second packet
opened on the same queue after the driver returned and overlapped the
copy. Windows recorded no matching run on the worker's copy node.
The [offline regression](../../tools/qwen4/test_cupti_worker.py) isolates
the overlap by holding synthetic counters and scheduler timestamps fixed.
The extra packet alone invalidates the match.

Admission identified the reviewed Windows clients and stopped at 26%
GPU utilization against a 15% ceiling. The next [qualification](TODO.md)
requires a calibrated execution source for the actual CUDA queue.
A successful probe on another context cannot qualify it.

### Isolating one upload

In the retained normal-flush trace, only 17 of 8,194 transfers overlapped
just one packet. Among the 5,719 with exactly one enclosing packet, none
had clock samples in both margins. In a separate 128 MiB upload, the
Windows submission landed inside the CUDA call. The hardware notification
arrived after the call, only 6.556 µs before CUDA execution. The trailing
event submitted two more packets before the upload began. These records
explain ambiguity in the join. They do not explain the missing worker
running states or the flat Windows copy counter.

One model-free capture on the RTX 4090 (621.47, WDDM 3.2, hardware
scheduling enabled) isolated the 128 MiB upload. Readback matched byte
for byte and all 12 activity records arrived on normal flush without loss.

NVIDIA records [copy timestamps on the GPU](https://docs.nvidia.com/cupti/13.3.0/api/group__CUPTI__ACTIVITY__API.html)
and converts them to the selected CPU timebase. Join
[Memcpy6](https://docs.nvidia.com/cupti/13.3.0/api/structCUpti__ActivityMemcpy6.html)
to the [driver call](https://docs.nvidia.com/cupti/13.3.0/api/structCUpti__ActivityAPI.html)
by correlation ID inside the worker lifetime. Verify device, context,
stream, direction, bytes, copy count and asynchronous channel type.
In the separate [Qwen4 replay](RESIDENT_CUDA.md#worker-copy-timing-on-the-4090),
all 41,913 calls had the async flag. The [channel type](https://docs.nvidia.com/cupti/13.3.0/api/group__CUPTI__ACTIVITY__API.html)
placed 13,548 copies on the asynchronous copy engine and 28,365 on the
compute channel. Keep each session's clocks and queue identities separate.

| Isolated upload | Elapsed time |
|---|---:|
| Driver call on the CPU | 4.887300 ms |
| CUDA copy on the GPU | 5.044848 ms |
| Windows hardware queue packet | 5.091000 ms |

The submission, sequence and fence identified one packet. Its interval
extended 317 ns before the CUDA start and 45,835 ns beyond the CUDA end.

**Independent execution timing failed.** The [verifier](../../tools/qwen4/paired_copy.py)
refused ambiguous scheduler history, including recycled queue handles
and unclosed intervals. An offline check of the raw events found both
surrounding Direct3D runs in the same scheduler record. Of 8,192 entries
on copy node 4, none belonged to the CUDA copy context. All six worker
copy counters stayed at zero across 18 samples. The worker's 3D counter
did advance.

Even before filtering by handle, no [scheduler transition](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_entry)
on node 4 could fall inside the packet under the recorded clock bounds.
The only two changes in the 30 ms calibration burst belonged to another
process and preceded the upload by at least 1.296 ms. Neither of the
overlapping [DMA packets](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#dma-packet)
belonged to the worker. Both ran on video encode node 7. No queue
timestamp or [DMA history](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_history_buffer)
record arrived. Of 9,921 calibration calls, 16 fit entirely inside the
end margin and none fit the start margin. The shortest took 2,400 ns.

The worker exited normally and released within 52 ms. The observer
drained without reported loss. The controller, worker, observer and
trace session were absent after shutdown. Other GPU clients remained,
so the board-wide timing exclusions stand. This control earns no LTS
credit. Keep the [timing gate](TODO.md) closed.

### Where Windows copy timing stops under HAGS

With [hardware-accelerated GPU scheduling](https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling/),
the GPU handles context switching. [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#gpu-context-switch)
uses DxgKrnl event 432 for running periods. A context switch describes
a state change. It need not coincide with a transfer boundary.

The isolated capture enabled both hardware scheduling log events (432
and 452). All 25 selected event definitions matched the local provider
and passed the keyword filter. The CUDA worker produced 51 copy-queue
packet pairs. Windows delivered the node 4 log while both queues were
alive. The same event contained the Direct3D running intervals
immediately before and after the upload.
The CUDA worker's last observed 3D interval ended at least 504 ms earlier.

There is also a gap at the end of the log. The first 2,526 of 4,098
[Direct3D COPY timestamp pairs](https://learn.microsoft.com/en-us/windows/win32/direct3d12/timing)
each fit a distinct running interval. The last observed start had no
matching end. The remaining 1,572 pairs lacked a complete interval.
[Flushing ETW](https://learn.microsoft.com/en-us/windows/win32/api/evntrace/nf-evntrace-controltracew)
drains the session buffers. It gives no guarantee that the GPU delivered
every entry in the [per-node scheduler log](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_buffer).

The separate Qwen4 trace had 126,668 worker copy-queue packet pairs,
zero worker copy states and six flat copy counters across 353 samples.
Of 13,548 asynchronous engine copies, 3,491 fell inside the outer time
span of the node 4 log. Another 126 touched its uncertain boundary and
9,931 began after it, including all 6,961 in `dev-blocks`. The outer
bounds do not prove continuous coverage. A longer drain alone cannot
explain the missing states between the Direct3D controls.

The traces cannot distinguish a driver omission from a scheduler logging
or export problem. There is no matched HAGS-off control.

### Comparing Windows scheduling modes

**Offline packet check only.** With hardware scheduling off, NVIDIA
describes [context activity](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#gpu-context-switch)
through [DMA packets](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#dma-packet).
The [decoder](../../tools/qwen4/dma_copy.py) checks one isolated upload
on the software scheduling path. Its [inert fixtures](../../tools/qwen4/test_dma_copy.py)
bind a client packet to the worker on copy node 4. They reject stale
lifetimes, foreign packets, competing work spanning the entire window,
preemption, faults, missing counters, dropped records and late cleanup.
The [native adapter](../../tools/qwen4/dma_packet.h) and Python emitted
identical rows for all six x64 packet events. The MSVC fixture also
exercised the sealed reader. Both `independent_gpu_timing` and
`timing_valid` remain false.

The retained capture lacks the DMA queue sequence, preemption state and
event 177. Never reconstruct those fields from timestamps. The original
[hardware reader](../../tools/qwen4/paired_copy.py) still rejects that
trace. The software reader rejects its profile before matching anything.

#### Diagnostic observer

The [diagnostic build](../../tools/qwen4/build_dma_observer.py) checks
the pinned [Windows observer](../../tools/qwen4/wddm_trace.cpp) before
adding the [queue and DMA projections](../../tools/qwen4/dma_observer.h)
in a temporary source file. The standard observer and LTS path stay
unchanged. Both provider enable and state capture select 26 DxgKrnl
events with mask `0x4004843`, including interrupt 177 version 1.

In an x64 MSVC developer shell run
`python -B -X utf8 tools/qwen4/test_dma_observer.py --native -v`.
Add `--keep-build DIR` with a new private directory to retain both
executables and `build.json`. The build links one observer object twice.
Only the [inert link](../../tools/qwen4/test_dma_observer.cpp) runs.
The [offline tests](../../tools/qwen4/test_dma_observer.py) feed synthetic
records through the registered callback and use a real control pipe.

* The three streams share one lock and one table of 64-bit handle aliases.
  Count a scheduling log (432) once for the callback ordinal even when
  it emits several records.
* A `P` checkpoint flushes all three streams without sealing them. An
  `X` requests shutdown. Drain callbacks through STOP and reader join
  before writing footers. Preserve each cumulative loss counter across
  flush and STOP. Malformed input, loss or incomplete shutdown fails.
* The synthetic hardware replay matched its prior result. The software
  fixture identified one packet. Neither check tested live ETW delivery
  or GPU execution.

#### Frozen scheduling comparison

The [plan verifier](../../tools/qwen4/hags_plan.py) reconstructs both
pending plans from the pinned upload and diagnostic build. Each has
54 pins. Both use the same observer, copy node and isolated transfer.
The session LUID stays unset until a fresh check of the adapter, driver,
all 15 engines and effective mode. Both plans are inert. The previous
nine-file launcher cannot execute this protocol.

On the pinned Windows installation, use the private plan directory and
the pair digest from the independent receipt. Run the frozen-pair
tests below before spending either approval. They require unused output
paths. After a refusal, keep the original files and spent marker intact.
Use `hags_plan.py check` to recheck plan identity without a new capture.

```powershell
python -B tools/qwen4/hags_plan.py check DIR --pair-sha256 PAIR_HASH
python -B tools/qwen4/test_hags_compare.py --frozen DIR --pair-sha256 PAIR_HASH -v
```

The [offline checks](../../tools/qwen4/test_hags_compare.py) ran the
inert executable linked from the same observer object. Both fixtures
acknowledged 16 records before dispatch. The [comparison reader](../../tools/qwen4/hags_compare.py)
binds the three stream prefixes, exit and memory recovery to a separate
`comparison-seal.json`. It rehashes all ten files before and after the
original reader runs. This preserves the nine-file hardware result and
checks `dma.jsonl` on **both** arms.

Missing or altered files, a swapped sidecar, stale identity, low memory,
loss, late drain and incomplete shutdown failed closed. Only the
software packet identity was established on the off fixture. Neither
arm earned execution timing or LTS credit.

#### Offline comparison supervisor

The [supervisor](../../tools/qwen4/hags_supervisor.py) runs only the
pinned inert observer and a Python echo. A named Windows Job excludes a
second arm for the same adapter. A separate Job contains the observer.
Each test ticket binds one output, pair, arm, supervisor digest and
simulated session. A spent ticket cannot be reused. The off fixture
assumes a separate hypothetical on control with missing execution
evidence. The successful on fixture cannot authorize that transition.

On Windows, exercise the [process tests](../../tools/qwen4/test_hags_supervisor.py)
with the retained inert build and independent pair hash.

```powershell
python -B tools/qwen4/test_hags_supervisor.py --frozen DIR --pair-sha256 PAIR_HASH -v
```

Use `--keep NEW_DIR` to retain the two successes and a prefix-loss
refusal. Keep the resulting hashes separately. The supervisor verifies
the flushed `P` reply before sending a request. It binds the reply to
the checkpoint, observer identity and acknowledged worker lifetime.
After closing the worker, it sends `X`, waits for observer exit and
empty Jobs, then checks the ten hashes and both seals. A valid late
reply, incomplete evidence or final loss cannot pass. Failed attempts
keep the evidence available at refusal.

Only the process identities, pipes, deadlines and cleanup are real.
The adapter samples, device clocks, GPU memory and packet records are
synthetic. Both replays retain `timing_valid=false`.

#### Comparison controller qualified offline

The [controller](../../tools/qwen4/hags_controller.py) command prints
the review packet and its digest. The [tests](../../tools/qwen4/test_hags_controller.py)
use disposable output paths and expired grants with a simulated clock.

```powershell
python -B -X utf8 tools/qwen4/hags_controller.py DIR --pair-sha256 PAIR_HASH
python -B -X utf8 tools/qwen4/test_hags_controller.py --frozen DIR --pair-sha256 PAIR_HASH --supervisor-receipt PRIOR/receipt.json --supervisor-sha256 PRIOR_HASH -v
```

Only a trusted owner may call `capture` with an independently approved
digest. A file cannot grant its own authority. The canonical approval
binds one pair, controller, arm, output and UUID. Its UTC FILETIME window
covers admission and dispatch for at most 45 seconds. The controller
exclusively creates a sibling `.spent.json` before hardware admission.
Even a busy slot or failed preflight spends the attempt. Keep that
marker and any refusal. A fresh challenge binds the boot, PID, creation
time and approval to the observer nonce.

The [Windows endpoints](../../tools/qwen4/hags_windows.py) check effective
mode, adapter and capacity before observation and again after `P`.
The controller verifies both Jobs, the pre-dispatch counter sample,
the monitor, process departure and all ten sealed files. Replay needs
the trusted approval and terminal hashes. The 20 offline checks rejected
both inert captures, a resealed imitation and substitutions of the real
observer and worker. No live observation or LTS timing was earned.

Only `HOLD_MISSING_WORKER_EXECUTION` permits review of a separate off
attempt. It requires intact Windows bookends and clocks with no competing
worker interval. For a plan folder named `plans`, preserve the separately
approved `plans-hags-off-change.json` and `plans-rollback.md` beside it.
The off grant pins these files, the on approval and receipt, and the
new boot. The controller never changes Windows settings.

#### HAGS-on checkpoint refusal

The single model-free attempt on 2026-12-29 passed the initial RTX 4090
check with HAGS enabled, all 15 engines and 23,105 MiB free. The observer
reported ready, then exited with code 6 before acknowledging `P`.
The CUDA probe never launched. Five of ten evidence files exist.

The [packet writer](../../tools/qwen4/dma_packet.h) reported 28 malformed
callbacks. All three Windows ETW loss counters were zero. The retained
rows contain 28 matching DMA stops and interrupts, 14 on each video
encode node (6 and 7), and no DMA starts. The observer did not record
the rejected event IDs or reasons. The missing starts alone cannot
identify which field failed. Both readers rejected the incomplete drain.

The controller and observer exited. The named ETW session and both Jobs
were absent at readback. The approval is spent. This failure gives no
evidence about CUDA execution and cannot justify switching HAGS off.
See the [offline follow-up](TODO.md#next-diagnose-dma-callback-rejection-offline).

#### Offline input contract

Keep the pinned 128 MiB upload, payload check, normal CUPTI flush, Job
and clock records. Use paired version 2 with effective HAGS off, confirmed
by the [adapter flags](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmdt/ns-d3dkmdt-d3dkmt_wddm_2_7_caps).
The seal must cover the nine original files plus `dma.jsonl`.

* Use the same DxgKrnl session, handle aliases, byte order and event count
  as the primary trace. Append `"dxg-dma-x64-v1"` and the list
  `[175,176,177,178,179,180]` to a copy of the supplement start row.
* Emit one `decode` row per selected event. Count primary events before
  this callback. Keep raw addresses out of the file. Match every 175/176
  boundary to the primary trace and every 178–180 notification to the
  supplement. Preserve [interrupt status](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ne-d3dkmddi-_dxgk_interrupt_type)
  on 177. Use the supplement footer with this file's row count and zero
  malformed or lost records.
* Replay with `python -B tools/qwen4/dma_copy.py DIR --plan PLAN --plan-sha256 PLAN_HASH --seal-sha256 SEAL_HASH`.
  Only the diagnostic build produces the DMA file. A successful replay
  identifies one submission and its packet. Windows event times alone
  cannot establish the required GPU clock bounds.

Run `python -B tools/qwen4/test_dma_copy.py` for the portable fixtures.
In an x64 MSVC developer shell, add `--native` to compile and run only
the [inert projection harness](../../tools/qwen4/test_dma_packet.cpp).
Neither check starts ETW or uses a GPU.

#### Controlled comparison and rollback

Obtain explicit permission for each capture. Use the same extended
observer, worker binary, RTX 4090 UUID,
OS, 621.47 driver, WDDM 3.2 and CUDA 13.3 stack. Verify the frozen pair
before collection. Enforce the 45-second limit, 22 GiB free host memory and
21,504 MiB free VRAM at admission, 2 GiB reserve and 15-second release.
Keep all raw evidence private. No inference, retries or quiet windows.

1. Record the original setting and verify effective HAGS on. Run one
   control with separate Direct3D COPY timestamps before and after the
   upload. Stop if admission, identity, clock, drain or cleanup fails,
   or if the on arm already provides the required evidence.
2. If only the CUDA witness is missing, obtain separate approval for the
   change, restarts and rollback. Save work and use the supported
   [Windows graphics setting](https://devblogs.microsoft.com/directx/navigating-the-redesigned-graphics-settings-page/).
   Stop if the switch is unavailable. Restart, verify HAGS off and rebind
   the adapter LUID, topology, processes and clocks. Run the same control
   once if independently admitted.
3. After any setting change, including on failure, close owned processes
   and the observer, restore the original setting, restart and verify
   the effective flag, adapter, driver and ordinary desktop operation.
   Keep the gate closed if restoration cannot be verified.

Require independent GPU-stamped execution around the CUDA copy under
full clock uncertainty, a positive worker counter and coverage through
the final control. A missing control makes the comparison inconclusive.
Even a successful comparison needs separate worker coverage and
[formal LTS qualification](TODO.md) on the selected profile.

### Worker and device observations

Shared v3 worker memory check
ran once without CUPTI. Both `dev-layout` and `dev-blocks` matched the CPU
answers, citations and all 23 decision hashes, including EOS. Both started
at position zero with prefix reuse off and passed exact reset. Warm
`dev-blocks` took 17.99 s to first token and decoded at 20.38 tokens/s.

Process-level replay
bound 73 positive Windows dedicated-memory readings to the worker's PID,
creation time and adapter. The charge peaked at 15,531,786,240 bytes.
It was absent by the first postflight sample, 461 ms after stdin closed,
with 24 other adapter entries still visible. The Job closed normally in
353 ms. Free VRAM rose from 22,264 MiB before launch to 22,411 MiB after
cleanup and stayed at or above 6,789 MiB. The observer and ETW session closed.

Another application remained on the GPU at postflight. The strict monitor retained
`GPU release unverified` because it requires an empty list of new GPU PIDs.
The worker's dedicated memory and the device recovery checks both passed.
Shared results earn no LTS timing credit. No quiet window or retry.

Formal LTS attempt
stopped before suite 1. Cancellation passed after acknowledgement, including
busy rejection and refusal of late delivery. A fresh worker matched the same
`dev-layout` answer, citation, seven CPU decision hashes and exact reset.
It exited normally and the Job closed in 459 ms. Four other GPU PIDs
appeared after admission. The 2 GiB reserve held, but total free VRAM
fell by 16,699 MiB, above the 16,384 MiB timing limit. With 23,098 MiB
free before launch, release required more than 22,074 MiB within 15 s.
The worker was absent from all 70 postflight samples. Free VRAM peaked
at 21,989 MiB and ended at 21,673 MiB. No suite timing credit or retry.

Offline release replay
confirmed the recovery PID had left the GPU by the first postflight sample,
within 569 ms of closing stdin. Free VRAM rose by 14,434 MiB between the
adjacent samples as that PID disappeared. The old trace lacks a dedicated
memory counter for the worker, so its exact byte contribution is unknown.
Replaying a simulated worker release still failed the device recovery gate.

A separate passive observation failed timing because other applications
used the adapter during all 61 intervals. No model ran.

Shared v3 worker capture
admitted once with 21,743 MiB free before launch. The optional Chromium
pair did not appear live. Offline replay
used the prior parent observation to reconstruct the pair. Seven mutations
failed closed. An unrelated process exit still excludes the full prior trace.

Both answers, citations, resets and 23 CPU decision hashes matched with
prefix reuse off. Warm `dev-blocks` measured 18.11 s TTFT and 20.41 native
tokens/s. CUPTI matched 41,913 calls, API records and device copies with
no drops or late copies through both release returns. The warm request
including reset used 26,284 copies and 6.035 s of device copy time.
The offline reconciliation
reproduced the original payload counters and matched both directions.

| Request | Logical upload | Layout metadata | CUPTI upload | Logical and CUPTI download |
| --- | ---: | ---: | ---: | ---: |
| `dev-layout` | 44,163,959,168 | 9,600 | 44,163,968,768 | 20,223,532,272 |
| `dev-blocks` | 36,086,061,704 | 9,600 | 36,086,071,304 | 24,204,758,976 |

All quantities are bytes. Placement counts once on the first request.
Device-to-device copies are separate. The GDN [value slice](../../candle-transformers/src/models/qwen4/gdn.rs)
has 4,096 columns and row stride 8,192. For multiple rows,
[`Tensor::reshape`](../../candle-core/src/tensor.rs) calls `copy_strided_src`.
The [CUDA backend](../../candle-core/src/cuda_backend/mod.rs) sends two dimensions
and two strides via `params_from_layout`, four 64-bit words. Each request
has five multirow chunks × 30 GDN layers × two passes including reset.
That produces 300 uploads of 32 bytes. A single row is contiguous.

CUPTI recorded no call stacks. Attribution uses the pinned source and
device order. Each descriptor follows the gate and beta/alpha readback
and precedes scan controls, gate, norm and projected output. All 600
multirow scans followed this sequence. The 1,260 one-row scans skipped
the descriptor. The model payload counters and historical grade stand.

The Job peaked at 16,685,752,320 bytes. NVIDIA reported at least 6,239 MiB
free. Normal EOF took 403 ms and owned release took 496 ms with 22,382 MiB
free. The worker and observer exited and ETW closed. A separate process
remained on the GPU and WDDM recorded overlapping activity. The strict
timing guard excluded the run. No retry or LTS credit.

Earlier v2 and v3 attempts stopped during admission on free memory,
stale samples or unrecognized processes. Those refusals remain closed.
The v3 batched reader matched all 139,442 records and exclusions on
replay, including a 527.54 ms checkpoint delay above the 500 ms limit.

#### Retained evidence

The following SHA-256 digests identify the local receipts for these
diagnostics. Only aggregate measurements are included here.

| Check | Receipt SHA-256 |
|---|---|
| Graph replay | `2441abeb43f589400772da36c167055828332f3db69396086b0b599adcec23c3` |
| Worker memory | `c34fa5591c900bfbdab2b0b662947c4ce3cb94d31f71a8af32ed3bfaeb5e8869` |
| Cancellation and recovery | `1d1d10726d6c0523e9af94986a4648f863ebb91439aa11e26cc31b5afeffe86b` |
| Shared worker capture | `045215009f98ae666e127e9ae98d09637ab235303c631adda4169cc203a3d878` |
| Transfer accounting | `f586f06d1f2211fcf278eec5ed79f7a06a09a3a5ddca1bd79b7a4cc2ea934b57` |
| Direct3D and CUDA control | `22fe843a5f34485e1012c70e9f732cb297fda554ff9db4660021cb7e3b9c9123` |
| Scheduler gap analysis | `3b5e5b25323118667e68701c29e073d8a9c8ee1b67e5a1e4990a24f25f6c41d1` |
| Isolated upload | `591304b401ce94ca76e8a0a0db3813bfc0b99171ad9dba1ffe427c6e2f05fbcc` |
| Offline attribution report | `ee80ff200e5f37e1b1fdc12730a1b7fde8b52f3c087206d1f65f750cf2f90f2a` |
| HAGS coverage and lifetime replay | `4d485af1a689583a00d8047ba80cd5caa14ab58aa8d10611fac615b82a0f8d8b` |

#### Earlier controls

The [Windows shutdown control](D:/Compact_Evidence/candle/runs/qwen4-cupti-retirement-15844b2b-20261227-01/controls.json)
reproduced the 12 s timeout without weights. With cuBLAS holding a second
reference, the old observer entered a forced flush during the legacy
release and never returned before termination. A single flush on entry to
the explicit driver release now drains the copy records. Both release
callbacks must return with unchanged counts. The mixed control reached
EOF in 101 ms and released its Job and GPU in 194 ms. Driver-only times
were 51 and 154 ms. Each matched six copies (25,165,848 bytes), with zero
drops. Replay rejected 187 altered or truncated captures and the old worker
trace. Short controls can fall between GPU polls. Device identity came from
CUPTI and the Job. No clean timing credit or new inference.

[One shared CUPTI capture](D:/Compact_Evidence/candle/runs/qwen4-worker-copy-15844b2b-20261227-02/receipt.json)
matched both answers, citations, 23 CPU hashes and two exact resets.
Warm `dev-blocks` took 16.72 s to first token and decoded at 24.35 native
tokens/s. The first drain matched 41,913 copies with no drops. The warm
request including reset accounted for 26,284 copies and 5.219 s on device.
A second primary context release has no recorded return or final drain.
The Job terminated the worker after the 12 s EOF timeout. Owned cleanup
took 12.15 s with 22,459 MiB free afterward. Coverage through exit remains
unproven. LTS admission stopped at 20% load (15% limit). No retry or timing credit.

[Earlier admission](D:/Compact_Evidence/candle/runs/qwen4-worker-copy-15844b2b-20261227-01/receipt.json)
stopped at 20,989 MiB free (21,504 required). The SDK control matched six
calls through context release (25,165,848 bytes, zero drops).

The [128 MiB control](D:/Compact_Evidence/candle/runs/qwen4-cuda-copy-15844b2b-20261227-01/receipt.json)
matched bytes. CUPTI measured 4.993 ms up and 5.080 ms down within
CUDA events of 5.324 and 5.096 ms. Channel 8 linked to node 4 submissions
42 and 47 despite zero Windows copy ticks in 11 samples and no switches.
It exited cleanly. At 22,950 MiB free, 21% load blocked admission.
Replay in the receipt directory with
`python <checkout>/tools/qwen4/cuda_copy.py control --plan copy-plan.json --sha256 <plan-hash>`.

[Queue replay](D:/Compact_Evidence/candle/runs/qwen4-queue-timing-15844b2b-20261227-01/receipt.json)
paired 335,111 submissions. An open desktop interval and missing execution
evidence for 125,923 worker copy notifications preclude timing credit.
The 4 MiB D3D12 probe took 186.72 µs on device versus 3,242.5 µs at the fence.
All 70 intervals had graphics and encoding (23,058 MiB free).

The [shared desktop diagnostic](D:/Compact_Evidence/candle/runs/qwen4-dev-blocks-15844b2b-20261227-01/receipt.json)
used executable `795704ab3116` after 15 s admission with 23,291 MiB free.
After a 4,232-token `dev-layout` primer, the 5,048-token `dev-blocks` case
measured 17.018 s to first token, 29.88 native tokens/s over 15 steps
and 28.79 streamed tokens/s through EOS. [Independent replay](D:/Compact_Evidence/candle/runs/qwen4-dev-blocks-15844b2b-20261227-01/independent.json)
matched both answers, citations, 7 + 16 CPU hashes including EOS and
exact resets from position zero with prefix reuse off. Peak Job was
15.50 GiB with at least 8,302 MiB free on the GPU. Normal exit released
the worker in 382 ms with 23,243 MiB free. Concurrent work and unresolved
queue activity excluded clean timing and speedup claims.

The [clock check](D:/Compact_Evidence/candle/runs/qwen4-clock-15844b2b-20261226-01/receipt.json)
stopped before launch on load and then low VRAM. Per-node
`D3DKMTQueryClockCalibration` paired GPU time with QPC for 48,843
entries on 15 nodes. Another 2,379 preceded capture. A [fence control](D:/Compact_Evidence/candle/runs/qwen4-clock-15844b2b-20261226-01/clock-controls.json)
detected delayed rendering and compute. Unresolved handles, incomplete
intervals and foreign work exclude clean timing.

The [first Windows check](D:/Compact_Evidence/candle/runs/qwen4-wddm-15844b2b-20261226-01/receipt.json)
refused an unlisted process and exposed a missing clock bracket.
The collector now records system and precise FILETIME bounds.
[Instrument checks](D:/Compact_Evidence/candle/runs/qwen4-wddm-15844b2b-20261226-01/controls-proof.json)
found graphics and compute on a shared node. ETW caught a 200 ms process
polling missed. All 14,337 scheduler entries in the passive trace fell
outside their GPU clock brackets. Arrival times cannot prove execution.

### Reproduce the Windows check

Build `tools/qwen4/wddm_trace.cpp` in a dedicated output directory
with x64 MSVC, `/std:c++17 /EHsc /O2 /W4 /WX /DUNICODE /D_UNICODE`
and `advapi32.lib`. In the [launch plan](RESIDENT_CUDA.md#windows-single-worker-lts-check),
pin the observer executable, C++ source, `wddm_clock.py`, `wddm_sensor.py` and
`wddm_timing.py` by absolute path and SHA-256. Set `wddm.observer` to
that executable, `wddm.luid` to the current CUDA adapter LUID,
`wddm.physical` to 0 and `wddm.engines` to the ordered lowercase PDH
engine names. Keep each `cases` entry's request-line `wire` hash,
prompt `ids` hash and `decisions` bound to the frozen CPU reference.

For a separately authorized shared observation, use a new plan and phase
`dev-blocks`. Set `diagnostic` to `shared-desktop-dev-blocks-v3` and keep
the original twelve-case packet. This profile requires 20,480 MiB free
throughout admission on both NVIDIA and WDDM readings. Historical v2
plans and formal LTS still require 21,504 MiB. Keep the 500 ms freshness
limit and 2 GiB running reserve. The worker receives only slots 0 and 2
with stream indexes 0 and 1. Bind exact image paths in `wddm.background`
and the System creation time in `wddm.system_birth`. Extra process instances
require pinned image and parent paths, PIDs and creation times in
`wddm.instances`. A shared result always has `timing_valid=false`.

Shared v3 alone may set `wddm.playwright_pair` to the expanded absolute
path `%LOCALAPPDATA%\ms-playwright\chromium-1208\chrome-win64\chrome.exe`.
Pin that path to SHA-256
`ff0c99fc5bb2301cad77930aa76e5354cf2a5fefb7efdcf3b3bc10ba0550c015`.
Keep it out of the desktop, background and instance lists. Both child
and direct parent must use that same image. Check distinct PIDs, stable
creation times, older parent and consistent roles across NVIDIA and
Windows observations. Replay the per-sample `pairs` from `admission.json`
and `counters.jsonl`. Missing evidence or disagreement blocks admission.

On formal or v3 NVML process refusal, keep `admission-processes.json` with
`owner.json` and `admission-refused.json`. Check both file digests and
the zero-based sample index. The launcher brackets the sample and image
lookups with Windows creation times. It checks the child and parent again
after hashing their images. Exit, PID reuse, missing identity or image
read errors make the observation unstable. An unlisted pair remains
refused even if stable. The [inert controls](../../tools/qwen4/test_wddm_timing.py)
exercise both roles and a real child exit. Never copy old process IDs
into a new plan.

For optional `dev-blocks` profiling only, build `tools/qwen4/cupti_worker.cpp`
with x64 MSVC C++17, `/MD /LD`, CUDA 13.3 headers and CUPTI's `cupti.lib`.
Pin that source, `cupti_worker.py` and both DLLs. Set `cupti_copy.dll` and
`cupti_copy.cupti` to the absolute paths of `cupti_worker.dll` and
`cupti64_2026.2.0.dll`. Only the child gets the profiler environment.
For the weight-free control, build `tools/qwen4/cupti_control.cpp` with
the same compiler, `/MT`, `cuda.lib` and `cublas.lib`. Use a fresh directory
per mode and a reviewed `control.json` with absolute paths for `exe`, `dll`,
`cupti`, `blas`, `lt` and `runner`, plus `gpu` UUID, `driver`, `mode` (`driver`,
`runtime` or [`timed`](RESIDENT_CUDA.md#worker-copy-timing-on-the-4090)) and a `pins` map of absolute paths to SHA-256 digests for
the images, sources and checker dependencies. The [mixed control plan](D:/Compact_Evidence/candle/runs/qwen4-cupti-retirement-15844b2b-20261227-01/mixedfixed/control.json)
shows the exact inputs. Run
`python tools/qwen4/cupti_control.py <directory> --sha256 <control-hash>`.
Require matching per-direction bytes, normal EOF, both release returns
in runtime mode and owned resource release. Keep the trace and Job even
on failure. Never reuse a consumed directory.

Replay a complete worker capture with
`python tools/qwen4/cupti_worker.py <arm>/dev-blocks --sha256 <plan-hash>`.
Keep `cupti.jsonl` and `cupti.json` with Job and Windows evidence.
Compare the replay separately, leaving the original capture intact.
`logical_bytes_match` compares model payload directly with device traffic.
It remains false when CUDA sends layout metadata. For the resident
single-stream profile, require `device_bytes_reconciled=true` and zero
`unexplained_upload` and `unexplained_download` under each request's
`accounting`. The verifier rejects missing, duplicated or misplaced
layout transfers. Reconciliation cannot grant timing credit.

Run unittest discovery in `tools/qwen4` for `test_wddm*.py` and
`test_cupti_worker.py`. Keep `smi.json`, `counters.jsonl`, `dxg.jsonl` and
`wddm.json`. Check 250 ms samples and DxgKrnl through cleanup. Reject
gaps over 500 ms, stale bindings, unknown activity, counter errors and
incomplete drain. Foreign GPU work excludes timing even for reviewed apps.

#### Worker memory release

Pin the `wddm` adapter for every new phase, including cancellation and
recovery. Interpret the `release` fields independently.

* `worker_departure_verified` requires Job cleanup, GPU visibility and
  subsequent PID absence within 15 seconds. The first postflight sample
  bounds the time of departure.
* `worker_vram.verified` also requires a positive Windows GPU Process Memory
  dedicated charge on the same adapter and process creation time. The
  charge must be zero or absent throughout postflight. Missing telemetry,
  stale samples or PID reuse block verification. Legacy `not_recorded`
  leaves the worker's byte count unknown.
* `device_postflight_recovered` requires free VRAM above the prelaunch
  value minus 1,024 MiB within 15 seconds. Changes in device totals include
  other applications. The original `owned_release` and the diagnostic
  `gpu_release_verified` retain the combined PID and device test.

A verified worker release cannot waive the device, reserve or timing gates.

## Resident prefill on the 4090

The [Windows receipt](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/receipt.json) binds working sources
over `15844b2b`, [the patch](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/candidate.patch)
and native CUDA executable `795704ab3116`. The 40-block GSQ-RCO
run used F32 KV, 6,144 positions, 1,024-token chunks, a 32-decision
limit and no expert cache or prefix reuse. The host rejected a competing request,
cancelled the acknowledged request and refused late delivery. A fresh
worker matched seven CPU decisions. [Independent replay](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/independent.json)
matched all 273 CPU logit hashes, 36 answers and their citations.
Every request started at position zero and reset exactly. Each launch
authenticated the model once.

| Launch | Cold TTFT (s) | Median warm TTFT (s) | Native tokens/s | Event tokens/s | Warm ≤20 s | Decode ≥30/s | Min free VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.11 | 13.24 | 32.18 | 31.03 | 11/11 | 8/12 | 6,842 |
| 2 | 37.36 | 13.09 | 35.89 | 34.42 | 11/11 | 10/12 | 7,125 |
| 3 | 38.55 | 13.18 | 35.49 | 34.08 | 11/11 | 10/12 | 8,054 |

Both rates are medians over 12 cases. Warm TTFT uses requests 2–12.
[Per-case results](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/case-metrics.json) show 33/33 warm
times within 20 s and 28/36 rates at or above 30 tokens/s.
Only `dev-absent` missed 30 at the three-launch median (21.74 tokens/s
on one decode step). The slowest warm first token took 16.05 s.
Peak suite Job memory was 15.75 GiB.
Every owned process and pipe closed. Maximum release including cancellation
was 1.22 s. Concurrent GPU processes excluded all three timings.
The first launch also crossed the board usage threshold while retaining
the 2 GiB free reserve.

The [three alternating pairs](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/compare/independent.json)
against `c3536a82` observed a 12.5% median first-pass prefill
reduction and 0.3% longer reset replay on the code prompt.
All six workers reproduced the 16 CPU decisions and exact reset.
Zero pairs qualified for a repeatable gain. See [resident placement and
profiling](RESIDENT_CUDA.md#resident-bf16-ple-and-sparse-row-reads).

## Shared desktop 4090 LTS check

The [December 26, 2026 receipt](D:/Compact_Evidence/candle/runs/qwen4-lts-local-15844b2b-20261226-01/receipt.json)
covers three fresh launches without a reserved window. It retains plan
`4a4ac951`, Windows binary `c3536a82`, the original cancellation and
recovery proof and the same CPU references. [Independent replay](D:/Compact_Evidence/candle/runs/qwen4-lts-local-15844b2b-20261226-01/independent.json)
matched all 24 completed answers, citations, 182 decision hashes and
24 exact resets. Each started at position zero with prefix reuse off.

| Launch | Cold TTFT (s) | Median warm TTFT (s) | Median native tokens/s | Min free VRAM (MiB) | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 58.09 | 18.27 | 27.33 | 6,604 | 12/12 exact, timing excluded |
| 2 | 55.34 | 19.75 | 24.10 | 6,449 | 12/12 exact, timing excluded |
| 3 | — | — | — | 1,636 | Stopped before the first decision |

Other GPU processes appeared during both completed runs. Across 22 warm
requests, 13 met 20 s. No case met 30 native tokens/s. [Prefill and its
reset replay](D:/Compact_Evidence/candle/runs/qwen4-lts-local-15844b2b-20261226-01/case-costs.json)
took 90.6% and 91.4% of worker wall time. These shared-host observations
cannot isolate kernel performance. No clean miss triggered Nsight.

An earlier admission check started no worker. Launch 3 then admitted
with 22,455 MiB free. A second GPU process appeared after acknowledgement.
The monitor stopped the owned Job at 1,636 MiB free, below the 2,048 MiB
reserve. The worker exited 124 with no answer or reset credit. The
[release check](D:/Compact_Evidence/candle/runs/qwen4-lts-local-15844b2b-20261226-01/released.json)
confirmed every owned process exited. Free VRAM rose to 16,512 MiB in the
first postflight sample and remained below the recovery threshold at 15 s.
The phase remains failed. No inference was retried.

## Coordinated 4090 LTS timing

**Two of three timings qualified on December 26, 2026.** The
[receipt](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/receipt.json) binds three new processes to
[plan `4a4ac951`](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/plan.json) and Windows binary
`c3536a82` on driver 621.47. The same 40-block GSQ-RCO profile uses
resident experts, F32 KV, 6,144 positions, chunks of 1,024 and a 32-decision
limit. Cancellation and recovery were rechecked from their original records.

[Independent replay](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/independent.json) verified
all 36 answers, citations, token sequences and resets, including all 273
CPU logit hashes through EOS. Every request began at position zero with
prefix reuse disabled. All three Jobs exited normally with empty membership.

| Launch | Cold TTFT (s) | Warm TTFT (s) | Native tokens/s | Event tokens/s | Cases ≥30 native | Peak Job (GiB) | Min free VRAM (MiB) | Release (ms) | Timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 40.46 | 15.31 | 30.22 | 29.31 | 6/12 | 15.83 | 7,787 | 321 | Excluded |
| 2 | 39.12 | 14.46 | 31.01 | 29.78 | 8/12 | 15.83 | 8,094 | 314 | Pass |
| 3 | 38.38 | 14.25 | 32.65 | 31.49 | 12/12 | 15.84 | 8,342 | 312 | Pass |

All 33 warm requests reached the first token within 20 seconds. The
[frozen gate](RESIDENT_CUDA.md#windows-single-worker-lts-check) uses each
launch's median warm TTFT and median native rate over all 12 cases.
[Event intervals](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/profile-outcome.json) include logit hashing
and instrumentation. Native step timers record whole milliseconds.
Both clean launches passed, so no additional profiler run was needed.

[Windows observations](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/window-analysis.json) cover
the reserved 04:25–05:00 UTC interval through early release.
[Three Chrome GPU processes](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/review.json) appeared after
launch 1 admission. One remained at postflight, triggering the timing
guard's `GPU release unverified` flag. Rust compilation also overlapped.
Qwen4 itself released normally. Launches 2 and 3 had no new foreign GPU
processes or observed competing builds. The [release check](D:/Compact_Evidence/candle/runs/qwen4-lts-window-15844b2b-20261226-01/released.json)
found all three workers, supervisors and the observer gone at 04:50 UTC
with 23,467 MiB free. The excluded timing remains in the record.

## Live 4090 single-worker qualification

**Exactness and cleanup passed. LTS timing remains on hold.** The
[local receipt](D:/Compact_Evidence/candle/runs/qwen4-lts-live-15844b2b-20261225-01/receipt.json) binds the
[working source](D:/Compact_Evidence/candle/runs/qwen4-lts-live-15844b2b-20261225-01/release-source.json) at base `15844b2b`,
[plan](D:/Compact_Evidence/candle/runs/qwen4-lts-live-15844b2b-20261225-01/plan.json), binary `c3536a82`, tokenizer, both GSQ-RCO
files, driver 621.47 and Windows Job helper. The profile uses 40 resident
blocks, F32 KV, chunks of 1,024, a 6,144-position limit, at most 32 decisions
and no prefix reuse. [Request events](RESIDENT_CUDA.md#windows-single-worker-lts-check)
are opt-in. The retained `cc27fceb0` executable stayed unchanged.

The native worker acknowledged the exact first request. The host rejected a
second submission as busy before dispatch. After the first matching token,
the host cancelled the ticket. Seven provisional decisions arrived in total.
The worker returned no complete reply. A late attempt to deliver a result
under the cancelled ticket failed. The host terminated the Job after a one-second grace period.
The process, handles and GPU allocation cleared in 1.28 s. A separate
process accepted the same bytes, matched all seven CPU decisions, verified
reset and released normally in 0.39 s. Both lifecycle runs saw concurrent
GPU activity and are excluded from timing.

Each fresh launch matched the same 12 frozen answers, citation sets, token IDs
and 91 CPU logit hashes including EOS. All 36 requests started at position zero,
replayed exactly after reset and used no prefix. Prompt lengths ranged from
4,215 to 5,295 tokens. All three Jobs exited normally with empty membership
and closed handles. Free VRAM returned to within the 1,024 MiB tolerance.
See the [independent readback](D:/Compact_Evidence/candle/runs/qwen4-lts-live-15844b2b-20261225-01/independent.json) for samples, process
identities and per-case results.

| Launch | Cold TTFT (s) | Warm TTFT (s) | Native tokens/s | Event tokens/s | Peak Job (GiB) | Min free VRAM (MiB) | Cleanup (s) | Timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 57.40 | 23.90 | 22.24 | 21.70 | 15.73 | 5,391 | 0.50 | Rejected |
| 2 | 57.99 | 21.26 | 25.14 | 24.45 | 15.74 | 7,236 | 0.39 | Rejected |
| 3 | 39.77 | 17.15 | 28.22 | 27.29 | 15.89 | 8,017 | 0.48 | Rejected |

Cold TTFT starts at process launch. Warm TTFT is the median from submission
to first token for requests 2–12. The decode gate uses the median of all 12
native rates. Event rates include hashing and tracing. Other GPU processes
were still visible at all three postflight checks. The monitor flagged
`GPU release unverified` for timing isolation in each case. It verified
the exit and VRAM recovery of the owned worker separately. Launch 1 also
exceeded the timing guard's 16 GiB drop in free memory. Only launch 3 met
the warm threshold of 20 s. None reached 30 native tokens/s.

The [CPU planner proof](D:/Compact_Evidence/candle/runs/qwen4-kv-admission-15844b2b-20261225-01/receipt.json)
covers synthetic KV admission at 64 and 65 positions. At 65, Q8_0 reduced
committed KV by 12,220 bytes with identical tentative and workspace charges.
Exact-budget admission, one-byte-short refusal and rejection of a 33-channel
Q8_0 head passed. Other KV formats and context lengths need separate live proof.

## Inert single-worker qualification

On Windows with Python 3.11 or newer, run the [lifecycle checks](../../tools/qwen4/test_single_worker.py)
from the checkout. The default Job helper is the retained
[resident runner](RESIDENT_CUDA.md#reproduce-the-comparison).
Pass `--runner PATH` for a relocated copy with the same SHA-256.

```powershell
python -X utf8 -B tools/qwen4/test_single_worker.py
```

The [host](../../tools/qwen4/single_worker.py) reserves one named Windows
Job per test slot before reading the packet. Each attempt owns one process
tree and one JSONL request. The fixture acknowledges the exact input digest
and Job members on stderr. Cancellation invalidates the attempt before stdin
closes. A second caller cannot queue a request. The host checks both output
pipes for EOF, empty Job membership, exit status, unchanged input bytes and
the fresh request's index, position, reset and prefix flags before delivery.

[Windows evidence](D:/Compact_Evidence/candle/runs/qwen4-lts-single-worker-15844b2b-20261225-01/receipt.json)
covers cancellation before output, after output was buffered and during
validation. A fresh attempt accepted the same 203 bytes that cancellation
refused. A stuck descendant holding a pipe required Job termination and
could not turn a clean parent exit into success. Abrupt owner exit also
released both processes. The cleanup ceiling is 15 seconds.

The inert checks use synthetic acknowledgements and reset fields. The
[live protocol](RESIDENT_CUDA.md#windows-single-worker-lts-check) verifies
actual greedy decisions and fresh context on the native GGUF worker.

## Implemented

- `candle-transformers/src/models/qwen4/ngram.rs`: validated checkpoint integer
  constants, single-sequence hash/history state, transactional chunk handling,
  reset, logical-row bounds and BF16 shard-relative/file-range calculations.
  Caller-selected limits bound dimensions, token count and output allocation.
- Eleven Rust tests compare the independent golden rows, raw cache history,
  chunking, EOS, reset, constants, all 128 shard boundaries and malformed inputs.
  All eleven passed on native Windows x64 MSVC.
- `candle-transformers/src/models/qwen4/ple_rows.rs` reads request-ordered
  little-endian BF16 rows using offsets from the admitted Safetensors header.
  It keeps the files open, caps header and batch bytes, retains zero row
  payload bytes, and exposes successful row read and byte counts.
- `layer_math.rs` implements per-stream one-plus RMSNorm and gated residual
  mix and combine. `ple.rs` reads BF16 rows, projects keys and values, applies
  per-stream gates, and runs nonzero dilated convolution. The session commits
  hash and convolution state together after a successful unpadded chunk.
- `moe.rs` routes with FP32 probabilities, casts selected scores after optional
  renormalization, and accumulates active fused experts by expert ID. The
  separately sigmoid-gated shared branch is added to the routed output.
- `gdn.rs` runs causal ShortConv, grouped FP32 recurrent updates and the
  direct-weight gated norm. It commits independent detached convolution and
  FP32 recurrent states together after each successful unpadded chunk.
- `qsa.rs` selects causal token groups from FP32 raw-key pooling and
  group-start RoPE. The CPU indexer keeps completed pools separate from the
  unfinished raw tail and commits both with the sequence position after a
  successful chunk. Equal scores favor earlier groups.
- `tools/qwen4/intake.py`: pinned metadata/header acquisition and offline
  inventory verification. The only allowed weight payload reads are 35 I64
  values, totaling 280 bytes. Ignored HTTP ranges are rejected before body read.
- `tools/qwen4/ngram_oracle.py`: pinned reference helper extraction plus two
  independently expressed EOS/history calculations. It needs only Python's
  standard library. The checked-in golden is reproducible from pinned sources.
- Native Windows LF checkout rules, bounded source reads, cached offline reuse,
  and idempotent output publication preserve byte identities and prior evidence.

## Executed evidence

### Released checkpoint tensor inventory

The offline role inventory accounts for all 1,466 tensors and
113,646,523,896 payload bytes. Text has 1,102 tensors, including separate
248,320-row input and output weights and 128 PLE table tensors. Vision
accounts for 333 tensors and MTP for 31. Every entry binds its role, dtype,
shape, source shard and absolute half-open file span. The role map rejects
missing and unknown text weights. The legacy header and PLE reports replayed
byte-for-byte, and all 32 Python tests passed.

The [inventory](D:/Compact_Evidence/candle/runs/qwen4-q4-3-inventory-publish-20261204/checkpoint-roles.json)
defines the first released-weight CPU gate. Layer 0 Gated DeltaNet needs nine
BF16 tensors in shards 31 through 33, totaling 67,436,928 payload bytes.
It uses deterministic five-row input, full prefill, cached 3+1+1 and reset.
The report separates static weights, logical caches, proposed workspace and
Job memory. The [layer-0 run](#released-layer-0-gated-deltanet-cpu-qualification) covers execution.

### Layer-0 Gated DeltaNet probe preflight

The authenticated shard extractor and separate pinned Transformers reference
runner are implemented. The exact released geometry passed the Windows
synthetic control with a five-row prefill, cached 3+1+1, and reset. All
30,720 compared BF16 output values and 163,840 ShortConv values were exact.
The largest FP32 error was 5.96e-8. The four focused Rust tests, 36 Python
tests, locked offline transformer check and strict library Clippy passed.
The Candle runtime peaked at 218,439,680 Job bytes under a 1 GiB cap. The
reference peaked at 1,286,234,112 Job bytes under a separate 2 GiB cap.
Both Jobs verified cleanup. [Preflight receipt](D:/Compact_Evidence/candle/runs/qwen4-real-gdn-preflight-20261204/summary.json).

### Released layer-0 Gated DeltaNet CPU qualification

The exact pinned shards 31–33 passed full-file SHA-256 verification, and
the preparer authenticated 67,436,928 bytes across nine BF16 tensors. The
same-weight Candle and pinned Transformers probes passed five-row prefill,
cached 3+1+1 and reset at the frozen tolerances. The first run exposed a
BF16 QKV reduction difference. The CPU BF16 QKV path now accumulates
separate FP32 blocks before casting, matching the checked prefill and
single-row reduction orders.

The corrected ShortConv cache matched exactly. The maximum query and
recurrent cache errors were 1.12e-8 and 7.45e-9 respectively. The maximum
BF16 output absolute difference was 4.88e-4, with every value within the
combined absolute or ULP bound. The 45-test Qwen4 suite, locked offline
transformer check and strict library Clippy passed. The final Candle Job
peaked at 221,777,920 bytes and verified release. The proof covers one GDN
layer on Windows CPU. [Real-weight receipt](D:/Compact_Evidence/candle/runs/qwen4-real-gdn-20261204/summary.json).

### Released layer-39 routed/shared MoE CPU qualification

The pinned layer-39 probe authenticated shards 31–33 and stored only the
36 selected expert rows and the full router and shared weights. Candle
matched all eight routing IDs and scores per token for five-row prefill and
single-row decode. Routed and merged BF16 outputs were bit-exact. The
shared branch and gated shared contribution stayed within one BF16 ULP.
The reference packet replayed byte-for-byte.

Ordered FP32 reduction of BF16 gate/up weights resolved the first prefill
differences. Converted weight bytes fell from 432 to 144 MiB in prefill and
from 96 to 32 MiB in decode. The focused debug run spent 328 ms and 73 ms
respectively in active expert conversion and peaked at 519,192,576 Job
bytes. The probe tracked resident weights separately. Native verification
passed 46 Qwen4 tests, the offline check and strict Clippy. The proof
covers one released MoE layer on Windows CPU.
[Receipt](D:/Compact_Evidence/candle/runs/qwen4-real-moe-20261204/summary.json).

### Optimized layer-39 MoE down-projection profile

Windows x64 Rust 1.97.1 with MSVC 14.44.35207 used Cargo release optimization
and two Rayon threads. Every primer and measured forward matched the frozen
routing IDs and BF16 acceptance bounds. Routed and merged outputs were bit-exact.

| Case | Samples | Active experts | New vs prior forward | Median conversion (ms) | Median routed (ms) | Converted (MiB) | Max Job peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold prefill | 5 | 36 | 36 | 13.87 | 52.97 | 144 | 495.1 |
| Warm prefill | 7 | 36 | 0 | 13.98 | 53.29 | 144 | 495.1 |
| Prefill after decode | 7 | 36 | 28 | 14.10 | 53.39 | 144 | 495.5 |
| Warm decode | 7 | 8 | 0 | 3.18 | 11.28 | 32 | 495.0 |

The first three rows time the same five-row prefill. Cold starts in a fresh
process after loading the packet. The changed case introduces 28 experts
after the eight-expert decode primer. Job peaks include packet loading and
any primer. Conversion accounts for about 26% of measured routed prefill
and 28% of routed decode. Each expert materializes one 4 MiB FP32 weight
buffer. Keeping every active projection resident would cost 144 MiB per
prefill layer. [Baseline measurement](D:/Compact_Evidence/candle/runs/qwen4-moe-down-profile-20261204/measurement.json).

### Direct BF16 layer-39 MoE down projection

The direct path reads resident BF16 expert weights and accumulates in FP32.
It retained exact routing IDs and bit-exact routed and merged output across
26 replay samples. FP32 down-weight conversion fell from 144 MiB per
prefill and 32 MiB per decode to zero. Whole-Job peaks remained near 495 MiB
with packet loading included.

| Case | Baseline routed (ms) | Direct routed (ms) | Median change | Direct Job peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Cold prefill | 52.97 | 40.02 | -24.5% | 495.6 |
| Warm prefill | 53.29 | 39.85 | -25.2% | 495.5 |
| Prefill after decode | 53.39 | 39.82 | -25.4% | 495.6 |
| Warm decode | 11.28 | 7.44 | -34.1% | 495.6 |

The result covers the pinned Windows CPU release build. The guarded CPU
path uses AVX2/FMA and the locked default GEMV/GEMM reduction orders.
[Direct measurement](D:/Compact_Evidence/candle/runs/qwen4-moe-direct-down-20261204/measurement.json).

### Bounded Q8 CPU loader slice

The pinned policy classifies all 1,102 text tensors. It plans Q8_0 storage
for 40 shared-expert down projections, retains 931 other BF16 tensors and
128 BF16 PLE row shards, and preserves three I64 buffers. The native
one-projection fixture reopened all 136 packed bytes, the BF16 router and
the exact released I64 constants. Packed F32 projection matched the
independent dequantized reference exactly for two-row and one-row input.
[Evidence](D:/Compact_Evidence/candle/runs/qwen4-q8-cpu-slice-20261204/closeout.json).

### Released layer-39 shared-expert Q8 CPU replay

The authenticated [released MoE packet](#released-layer-39-routedshared-moe-cpu-qualification)
supplied the original down weight, BF16 router, gate/up weights and hidden
rows. Two Windows CPU runs reproduced the GGUF and retained SafeTensors
byte-for-byte. The packed down weight used 1,114,112 bytes versus 2,097,152
BF16 bytes. Prefill and decode each recorded one native Q8 matmul.

The BF16 shared-expert oracle passed before all three projections used the
same F32 activation rows. The dense Q8 reference decoded the signed codes
and F16 scales explicitly.

| Case | Outputs | Packed vs dense Q8 max abs | Packed vs BF16 max abs | Packed vs BF16 relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 10,240 | 1.01e-06 | 0.01068 | 0.790% |
| Decode | 2,048 | 2.98e-07 | 0.00936 | 0.857% |

[Packet hashes, metrics and Job receipts](D:/Compact_Evidence/candle/runs/qwen4-q8-layer39-cpu-20261204/measurement.json).

### Connected layer-39 Q8 shared-expert CPU branch

The opted-in packed block uses the admitted Q8_0 shared down weights and BF16
experts. Native CPU Q8 consumes F32 activations, then the block casts once to
BF16 before the shared gate and merge. The authenticated layer-39 trace kept
exact routed IDs, routed outputs and sigmoid gates across five-row prefill
and one-row decode. Each case recorded one native packed CPU matmul.

| Case | Gated shared relative L2 | Merged relative L2 | Merged max abs |
| --- | ---: | ---: | ---: |
| Prefill | 0.830% | 0.176% | 0.015625 |
| Decode | 0.889% | 0.132% | 0.015625 |

The reference uses the full released router and authenticated active expert
rows. A synthetic packed block also passed the public forward path.
[Mixed-branch measurement](D:/Compact_Evidence/candle/runs/qwen4-q8-shared-branch-20261204/measurement.json).

### Released layer-39 indexed-attention CPU qualification

The probe authenticated shards 32–33 from the pinned revision and extracted
nine BF16 tensors for main attention and its indexer. The same-weight
Transformers trace replayed byte-for-byte. Windows Candle matched the
selected token sets, normalized and rotated projections, main KV, pooled
and tail indexer state, gated context and output through 15-row prefill,
cached 3+1+6+4+1 and reset. Reset reproduced Candle output exactly.

The released budget of 2,048 left all 15 tokens visible. A separate diagnostic
budget of eight left 11 visible at the final query, including three tail tokens.
The unmasked control changed context by up to 1.125. Every BF16 comparison
met the absolute-or-ULP bound. The maximum output absolute delta was 0.00390625,
and the pooled and tail state matched exactly. The focused Job peaked at
203,300,864 bytes and verified cleanup. All 47 Qwen4 CPU tests passed along
with the locked offline transformer check and strict Clippy.
[Receipt](D:/Compact_Evidence/candle/runs/qwen4-real-attention-20261204/summary.json).

### One packed Q8 shared-expert branch in the tiny CPU session

A paired synthetic BF16 checkpoint and an opted-in Q8_0 layer-0 shared down
projection passed on Windows CPU. The packed model used one native Q8
matmul per forward. The same 15 tokens produced identical logits and final
caches in one call and in chunks of 3+1+6+4+1. Reset reproduced every cached
step and its logits exactly.

| Case | Logits | Max abs vs BF16 | Relative L2 vs BF16 | Changed greedy IDs |
| --- | ---: | ---: | ---: | ---: |
| Full | 960 | 3.906e-03 | 0.387% | 5/15 |
| Chunked prefill | 896 | 3.906e-03 | 0.391% | 5/14 |
| Cached decode | 64 | 1.953e-03 | 0.335% | 0/1 |

The results cover the bounded synthetic session and one packed projection.
[Checks and source binding](D:/Compact_Evidence/candle/runs/qwen4-q8-text-session-20261204/closeout.json).

### Released layer-39 routed Q8 down projection

Windows CPU verified the 36 authenticated expert matrices. Packed resident
weights fell from 72 to 38.25 MiB. Readback was exact. Dequantized F32 parity
passed, with exact full-router IDs, gate/up and shared outputs. Prefill and
decode dispatched 36 and 8 packed matmuls. Merged relative L2 versus BF16 was
0.324% and 0.290%. Warm routed medians were 38.31/40.54 ms for packed/BF16
prefill and 7.50/7.39 ms for decode. The mixed-reference Jobs peaked at
496 MiB. The replay covers this sparse layer packet.
[Timings, hashes and commands](D:/Compact_Evidence/candle/runs/qwen4-routed-down-q8-20261204/closeout.json).

### Bounded CPU numerical refusal

Checkpoint admission rejects non-finite FP32 and BF16 tensor values. The
session rejects non-finite final logits inside its cache transaction. A
finite-weight synthetic overflow retained the previous position and all
logical caches. A valid continuation matched the untouched control exactly.
Windows MSVC passed 51 Qwen4 tests with six asset-backed probes held, plus
locked offline CPU crate checks and strict transformer Clippy.
[Local proof](D:/Compact_Evidence/candle/runs/candle-text-audit-dropin-20261204/closeout.json).

### Q4-3 tiny CPU text graph and native tokenizer

The Windows x64 MSVC gate passed 43 Qwen4 Rust tests, the locked offline
check of four CPU crates and strict transformer-library Clippy. The synthetic
checkpoint runs three GDN layers and one selected attention layer. PLE runs
at decoder index 1, and each layer has separate attention and MoE residual
mixes. The two attention geometries are 16 query / 2 KV heads with width 256
and 4 / 1 with width 128 for the indexer. Fifteen tokens compete under an
8-token selection budget. The reference compares actual selected output
with a dense additive mask and distinguishes an unmasked output.

Full prefill, split chunks, incremental decode and reset matched all 64
logits per token and exact greedy IDs in each precision. FP32 uses 2e-6
absolute error. BF16 uses 2e-4 absolute error or two BF16 ULP. Named
intermediates, selected IDs and cache samples are also checked. The
synthetic Safetensors checkpoint reload reproduced the logits exactly.
Padding, invalid input, a late PLE byte-limit refusal and an injected
output-head failure preserve the live session and its next valid output.
The QSA regression rejects non-finite inputs and finite overflow before
cache commit, including overflow in the raw dot product before ReLU.

Native prompt encoding matched all ten released-tokenizer cases exactly,
including the 36-ID publisher example. The text-only encoder and synthetic
64-token graph have separate vocabularies. All 28 Python tests passed, and
the selected-attention and model goldens regenerated byte-for-byte.
[Source-bound proof](D:/Compact_Evidence/candle/runs/qwen4-tiny-cpu-20261204/summary.json).

The [pinned tokenizer](SOURCES.md#cpu-tokenizer-fixture) reproduced ten exact
text prompt ID sequences offline on Windows. The public tokenizer and an
explicit segment replay both match the 36-ID publisher example. System,
user and tool cases keep protocol-looking message text as ordinary BPE.
History retention and all four thinking efforts have separate cases.
Composed and decomposed Unicode each round-trip with distinct IDs.
PLE hash EOS is `248044`. The generation stop IDs are `248046` and `248044`.
The CLI returned the same 217 IDs for the frozen tool prompt. All 28 Python
tests passed and the golden fixture regenerated byte-for-byte.
[Local receipt](D:/Compact_Evidence/candle/runs/qwen4-cpu-tokenizer-20261204/summary.json).

The standalone QSA indexer passed 33 Qwen4 Rust tests on Windows x64 MSVC,
including six new QSA tests, the locked/offline transformer check and strict
Clippy. The diagnostic fixture matches projected keys, FP32 pooling,
cast-before-normalization, partial RoPE, scores and cache state. The separate
target case uses four query heads, one KV head, width 128 and 64 rotary channels.
Both precisions match exact selected IDs across full prefill, the `3+1` boundary,
cached steps and reset. At token 15, the 8-token budget selects two of three
complete groups and three unfinished tokens. The cutoff-tie test favors earlier
groups. Rejected chunks leave the next valid result and live state identical
to the untouched control. The pinned oracle reproduced the golden byte-for-byte.
[Native log](D:/Compact_Evidence/candle/runs/qwen4-cpu-qsa-20261204/qsa-attempt-1.log)
and [Job receipt](D:/Compact_Evidence/candle/runs/qwen4-cpu-qsa-20261204/qsa-attempt-1.job.json).

The Gated DeltaNet passed 27 Qwen4 tests on Windows x64 MSVC and the locked
offline CPU crate check. A nine-token fixture with two key heads and four
value heads matched projections, ShortConv, update and decay gates, normalized
query/key tensors, attention, direct-weight norm, output and both caches.
FP32 error stayed within `2e-6` absolute and BF16 within one ULP. The reference
uses its chunked prefill and single-token decode operations. Candle uses one
sequential FP32 scan across both. The fixture also checks a distinct SiLU
output gate, both detached cache allocations and an unchanged continuation
after invalid chunks. [Native log](D:/Compact_Evidence/candle/runs/qwen4-cpu-gdn-20261204/gdn-native-1.log).

The routed/shared block passed the Windows x64 MSVC gate with 24 Qwen4 Rust
tests and a locked offline CPU crate check. Five synthetic tokens reach all
five experts. Separate FP32 and BF16 traces cover both renormalization
settings, exact selected IDs, intermediate projections and both branches
through their merged output. FP32 tensors matched within `2e-6` absolute
error and BF16 tensors within one ULP. A BF16 replay verified rounding after
each expert addition and distinguished expert-ID order from score order.
The pinned reference and Candle both selected `[2, 3, 1]` in FP32 and
`[2, 3, 0]` at the measured BF16 tie. Candle uses ascending expert ID for
equal probabilities. [Native log](D:/Compact_Evidence/candle/runs/qwen4-cpu-moe-20261204/moe-native-1.log).

The cache recheck passed 21 Windows x64 MSVC Rust tests and the locked
offline CPU crate check. After seven-token prefill the fixture's cache
owns 24 BF16 values (48 bytes) at offset zero. The baseline cloned all
66 values and retained the prefill graph. The current cache detaches
the history before materializing just its four rows, while the returned
output still tracks its input when requested. The golden and rollback
comparisons passed again at their existing tolerances.
[Cache recheck](D:/Compact_Evidence/candle/runs/qwen4-ple-layer-review-20261204/cache-final.log).

The original Windows x64 MSVC suite passed 20 Qwen4 Rust tests and the locked offline
CPU crate check. Named FP32 and BF16 traces matched the pinned fixture for
prefill, cached decode and reset. BF16 grouped RMSNorm and embedding lookup
matched exactly. Other BF16 activations stayed within one BF16 ULP, and FP32
activations stayed within `2e-6` absolute error. FP32 activation math with one
cast per operation resolved the first BF16 gate mismatch. A bounded row-read
refusal after prefill left both caches unchanged, and the continuation matched
the untouched control exactly.
[Native log](D:/Compact_Evidence/candle/runs/qwen4-ple-layer-20261204/layer-native-2.log).

The Windows x64 MSVC suite passed all 17 Qwen4 tests, including six row-reader
tests. A tiny table in three files covers eleven numerically indexed shards.
Seven requested rows used 28 payload bytes per call under a 32-byte ceiling.
Duplicate and cross-shard results matched the dense fixture cold and on
repeat. Windows denied write and rename access while the file was open.
The locked offline CPU crate check passed. The fixture tests qualify synthetic
rows. See [released BF16 admission](#released-text-cpu-admission) for the Windows checkpoint tests.
[Native log](D:/Compact_Evidence/candle/runs/qwen4-ple-reader-20261204/rows-native.log).

The foundation's 18 Python tests passed. The intake recheck passed 19 tests
with the added late-writer regression. An offline reconstruction from 81
retained HTTP responses rebuilt the input cache, reproduced both audit files
byte-for-byte, and rejected competing metadata and header writes without
replacing them. [Intake replay](D:/Compact_Evidence/candle/runs/qwen4-ple-review-20261204/replay-intake.log).
All 33 real checkpoint headers were audited against the pinned
index: 1,466 tensors, contiguous spans, exact shape/dtype byte sizes and source
file sizes. The three I64 buffers matched the independently derived constants.
The pinned source regenerated all five golden cases byte-for-byte at SHA-256
`19794b661bffeea9253c11894a09b2841b54e159fb1a9c1e5f15b5d612a8222d`.
The Rust golden comparison and locked/offline crate check passed with
Rust 1.97.1, MSVC 14.44.35207 and Windows SDK 10.0.26100.0. See the
[native terminal log](D:/Compact_Evidence/candle/runs/qwen4-ple-bootstrap-20261204/qwen4-native-final.log)
and [Job receipt](D:/Compact_Evidence/candle/runs/qwen4-ple-bootstrap-20261204/qwen4-native-final.job.json).
Rustfmt, the native Summary Bank, overlay ownership and the LFM2-VL manifest
verifier also passed.

| Checkpoint component | Payload bytes | Interpretation |
| --- | ---: | --- |
| Language weights excluding PLE table | 70,075,214,360 | Includes 35 I64 constants; other elements are BF16 |
| PLE table | 40,960,917,504 | 128 tensors, each 1,250,028 by 128 BF16 values |
| Vision | 893,142,496 | Separate model component |
| Stored MTP tensors | 1,717,249,536 | Shared embeddings prevent equating the advertised MTP parameter count with additional stored weights |
| All tensor payloads | 113,646,523,896 | Headers and file prefixes add 198,656 bytes |

PLE contains 160,003,086 logical rows and 498 physical padding rows. One token
selects 16 rows, or 4,096 BF16 payload bytes before page/cache overhead. This
justifies a bounded row reader and cache; it does not predict storage latency,
resident memory or tokens per second. The large table must not be passed
through a loader that dequantizes or copies the whole embedding by default.

## Released text CPU admission

[Shard admission](D:/Compact_Evidence/candle/runs/qwen4-released-loader-admission-20261204/closeout.json)
authenticated 77 layer-39 ranges from shards 31–33. The [serial CPU executor](../../candle-transformers/src/models/qwen4/serial.rs)
passed the bounded fixture's complete logits, named stages, caches, reset
and rollback. All 33 released shards passed SHA-256. The connected BF16 and
shared-down Q8 traces completed both schedules with exact reset. Matching the
publisher's exact-tie rule restored top-token agreement at all six positions,
with remaining logit error. [Connected CPU trace](D:/Compact_Evidence/candle/runs/qwen4-released-cpu-trace-20261204/closeout.json) · [Matched tie-policy replay](D:/Compact_Evidence/candle/runs/qwen4-publisher-ascending-ties-20261204/closeout.json)

The grouped RMSNorm repair preserved the layer-0 recurrent cache witness on
both schedules. The remaining split-prefill mismatch first appeared in the
layer-1 PLE projections on the three-token prefix. Matched-input replay also
isolated the cached GDN query reduction, the GDN and hyper-connection
projections, and the routed and shared expert reductions. The repaired CPU
path selects expert 204 through the existing tie rule at layer 2, position 4.

Both schedules choose token 198 at position 4 and match all six publisher
top tokens. The margins over token 3296 are 0.03125 for `5+1` and 0.125 for
`3+2+1`. Reset reproduces all logits and logical cache digests bit-for-bit.
The layer-0 witness error is 5.83e-11 or less. Peak Job memory was 3.01 GiB
under the 5 GiB cap. The maximum logit errors are 0.625 and 0.451171875.
This evidence covers the pinned six-token BF16 CPU profile.
[Windows BF16 parity receipt](D:/Compact_Evidence/candle/runs/qwen4-split-prefill-repair-20261204/closeout.json).


### Layer-15 publisher-prefix localization

The retained layer-12 candidate preserves all six top tokens and exact reset.
Its split peak, 0.46875 at zero-based position 3, exceeds 0.451171875.
Full tensors located an earlier layer-14 prefill mix-down discrepancy.
One reduced value changed 118 mixed input values in the first chunk.
Publisher-order mix-down removes that discrepancy. The same ordering on
layer-15 Q/gate, key and value projections makes the mixer exact on
publisher inputs and cache. All 4,102 selection IDs already matched for
the affected chunk. [Windows layer-15 receipt](D:/Compact_Evidence/candle/runs/qwen4-layer15-prefill-20261205/closeout.json).

`5+1` peak 0.59375, fifth token 3296. `3+2+1` peak 0.75, fifth token 3296. The combined repair made layer 15 exact for the affected split chunk and reduced position-3 error to 0.09375.
The layer-14-only control returned `5+1` peak 0.5625, fifth token 198. `3+2+1` peak 0.46875, fifth token 198.
Both experiments preserved the layer-0 witness and exact reset.
The experimental runtime patches stay in scratch while the frozen CPU gate is open.

### Released CPU arithmetic and shared-down storage

Qwen4 selects released arithmetic from the admitted checkpoint profile.
The independent shared-down storage choice dispatches the packed Q8_0
matmul while leaving routed and other BF16 operations on the released
arithmetic path. The serial executor still packs the shared weights from
authenticated BF16 tensors on every forward. Persisted packed loading
has its own gate.

A clean Windows x64 replay at the published `17b1df7a` base plus the local
repair authenticated all 33 shards. Each BF16 forward dispatched zero packed
matmuls and reproduced the accepted whole logits, logical cache hashes and
layer-0 witness exactly. Each Q8 forward dispatched 40 native shared-down
matmuls. Both modes reproduced their own logits and caches on reset.
Matched initial layer-0 attention input, attention residual and expert IDs
were bit-exact between modes.

| Schedule | BF16 max error vs tie-normalized publisher | Q8 max error vs tie-normalized publisher | Q8 max error vs BF16 |
| --- | ---: | ---: | ---: |
| `5+1` | 0.625 | 0.625 | 0.5625 |
| `3+2+1` | 0.451171875 | 0.59375 | 0.484375 |

Both produced `[25, 271, 6065, 3296, 198, 198]`. The Q8 `5+1` fifth
position chose 198 on a logit tie with 3296. The Q8 split error exceeds
the BF16 ceiling. The original publisher without tie normalization is
retained separately in the receipt. Peak Job memory was 3.02 GiB in both
modes with verified cleanup. Peak booked weight staging was 3,076,571,136
bytes and peak transactional cache was 130,301,968 bytes. Workspace used
the existing 512 MiB reservation and known-buffer accounting. The Job peak
includes allocator scratch, for which the run did not measure a separate
peak. [Windows arithmetic and dispatch receipt](D:/Compact_Evidence/candle/runs/qwen4-q8-arithmetic-20261205/closeout.json).

The accepted BF16 profile, layer-14-only experiment and layer-22/23
experiment have separate replay identities. Reconstructing both experimental
patches reproduced their exact trees. The layer-22 probe reproduced all 48
retained tensors and matched the publisher mixer at position 1 for both
schedules. The first connected layer-22/23 diagnostic selected 3296 fifth on
`3+2+1`. [Source and replay lineage](D:/Compact_Evidence/candle/runs/qwen4-q8-arithmetic-20261205/lineage.json).

### Bounded BF16 CPU parity

The sealed Windows candidate at tree
`7fe933c65b14b84888e545c6ffab17cc00602794` passed the six-token CPU gate.
The ordered attention mix-down fixed the layer-29 input on the first split
chunk. Ordered Q/gate, key and value projections fixed the separate
layer-15 split tail. The layer-17 routed down projection and layer-13
cached query scale fixed the next reproduced boundaries. The latter now
matches the publisher's normalization order and FP32 division.

| Schedule | Maximum logit error | Ceiling | Fifth token |
| --- | ---: | ---: | ---: |
| `5+1` | 0.25 | 0.625 | 198 |
| `3+2+1` | 0.375 | 0.451171875 | 198 |

All six IDs and the layer-0 witness matched. Split token 198 wins an exact
logit tie with 3296. Reset reproduced the candidate's logits and cache
digests byte-for-byte on both schedules. Booked weight staging peaked at
3,076,571,136 bytes and transactional cache at 130,301,968 bytes. Workspace
retains the 512 MiB reservation. The overall peak and verified Job cleanup
are recorded separately. This evidence covers the authenticated BF16 six-token Windows CPU profile.
The local working candidate composes the earlier Q8 dispatch and GGUF PLE
changes and reproduced both sealed runs byte-for-byte, including reset.
The focused suite covers Q8 dispatch and GGUF admission. A released Q8
model run on this composed source remains a separate gate.
[Sealed BF16 receipt](D:/Compact_Evidence/candle/runs/qwen4-layer29-split-tail-20261205/closeout-b.json) ·
[Local integration receipt](D:/Compact_Evidence/candle/runs/qwen4-layer29-split-tail-20261205/composed-closeout.json).

### Bounded BF16 prompt-to-answer

`qwen4` uses the pinned template with thinking disabled. Prompt and answer
share 32 positions by default. Use `--bf16-context 48` for dense BF16.
Prefill uses five-token chunks. EOS IDs 248046 and 248044 are reported
separately. The six-token diagnostic remains a separate profile.

In the Candle checkout, set `$inputs` to the pinned intake, `$vocab` to
`tiktoken.model`, and `$shards` to the directory of 33 pinned shards.

```powershell
cargo run --release --locked --offline -p candle-examples --example qwen4 -- --inputs $inputs --vocab $vocab --shards $shards --prompt "Say OK." --max-new-tokens 5 --verify-reset
```

JSON reports the answer, token IDs, stop reason, timings and each logit
row SHA-256. `--verify-reset` replays the same session and checks exact
logits and answer. Oversized requests fail before shard authentication.

At 32 positions, the 26-token BF16 prompt returned `OK.` with EOS 248046,
exact reset and matching publisher decode. 31+2 failed before shard access.
The receipt includes the 31+1 boundary, timing and 3.05 GiB Job peak.
[Generation receipt](D:/Compact_Evidence/candle/runs/qwen4-prompt-cpu-20261205/closeout.json).

The BF16 36+4 pilot passed early refusal, three cached steps and exact reset
at 3.05 GiB peak.
[48-position proof](D:/Compact_Evidence/candle/runs/qwen4-bf16-context48-20261206/runtime-verification.json).

Both CPU modes passed 46+2 with exact reset and early refusal at 49.
[Boundary proof](D:/Compact_Evidence/candle/runs/qwen4-context48-boundary-20261206/verification.json).

The scoped CPU tree `8d27b337` passed the Windows build, tests and strict
Clippy. The re-run scored BF16 4/4 (sealed teacher)
and scoped Q4_K_M 4/4.
[Scoped proof](D:/Compact_Evidence/candle/runs/qwen4-scoped-cpu-candidate-win-20261206/closeout.json).

The 48-position gate failed at BF16 4/4 and Q4_K_M 3/4.
Pinned ggml matched all nine rows of the Unicode-copy miss.
[Verdict](D:/Compact_Evidence/candle/runs/qwen4-bf16-context48-20261206/quality/verification.json)
· [ggml](D:/Compact_Evidence/candle/runs/qwen4-unicode-ggml-replay-20261206/verification.json).

The fresh framing gate scored BF16 4/4 and Q4_K_M 4/4.
[Fresh verdict](D:/Compact_Evidence/candle/runs/qwen4-unicode-copy-development-20261206/fresh-quality/verification.json).

### Persisted layer-39 Q8_0 shared down on Windows CPU

Use `--q8-shared-down-dir $package` with the bounded `qwen4` example above.
The directory contains the exact `shared-down.gguf` and
`retained.safetensors` from the
[layer-39 packet](#released-layer-39-shared-expert-q8-cpu-replay).
Admission verifies both files and the 1,114,112-byte payload read back from
the resident Q8_0 tensor. The publisher's one-based PLE layer 2 corresponds
to zero-based tensor layer 1 in the sidecar. The prompt path still uses the
pinned BF16 router, PLE tables, routed experts and remaining projections from
the original shards. Require one native packed CPU matmul per forward.

For a decision-row comparison, give each run a distinct
`--record-logits <new-file>` path. The file contains little-endian F32 rows in
decision order, including the row whose argmax is EOS. The example emits
the number of native packed shared-down matmuls and row hashes in its JSON.
The destination must be new, and its parent filesystem must support hard
links. Candle checks the output path before shard authentication. It publishes
the complete capture after generation and any requested reset check. A
competing writer keeps its file.

For `Say OK.`, both profiles produced IDs 3793 and 13, decoded as `OK.`,
then stopped at EOS 248046. The BF16 control reproduced all three pinned
logit rows byte-for-byte. The persisted run issued eight native matmuls
across six prefill chunks and two cached decode steps. The maximum
absolute logit difference was 0.125 across the three 248,320-entry rows.
The Q8 process peaked at 3.05 GiB under the 5 GiB Job cap and released
all owned processes. A same-length one-byte GGUF edit failed before shard
access. This qualifies one persisted layer on the 32-position Windows CPU
prompt path on that receipt's source.
[Windows proof](D:/Compact_Evidence/candle/runs/qwen4-persisted-shared-down-20261205/closeout.json).

The Windows CPU profile at `22d36d0a` covered natural EOS, a Unicode
prompt with a two-token budget, and a 31-token prompt with one token
of available context. All six next-token decisions matched BF16.
Both modes reset exactly, and both refused the 33-position request
before shard authentication or output creation. The maximum absolute
logit difference was 0.125 and peak Job memory was 3.05 GiB under the
5 GiB cap. Broader prompt quality and additional packed layers need
separate proof. [Prompt profile receipt](D:/Compact_Evidence/candle/runs/qwen4-layer39-prompt-profile-20261205/comparison.json).

### Persisted layers 38 and 39 shared down on Windows CPU

Supply `--q8-shared-down-layer38-dir <package>` together with the
existing `--q8-shared-down-dir <layer39-package>` option. Candle
checks each package and reads back 1,114,112 packed weight bytes per
layer. Every successful forward checks one native shared-down dispatch
at each selected layer. Existing BF16 tensors provide the router, PLE,
routed experts and remaining projections. The packed-weight payload is
2,228,224 bytes across both layers.

All six greedy decisions matched the pinned BF16 captures. Full-row comparison covered
1,489,920 logits and measured maximum absolute error 0.125
on the 32-position Windows CPU profile. All three prompts reset to the
same answer, dispatch count and complete decision-logit hashes.

| Case | Native packed matmuls | Max absolute error | Peak Job memory |
| --- | ---: | ---: | ---: |
| EOS | 16 | 0.125 | 3.06 GiB |
| 31-token prompt | 14 | 0.125 | 3.06 GiB |
| Unicode | 14 | 0.125 | 3.06 GiB |

The two-layer runs used four Rayon threads under the 5 GiB cap. The
retained BF16 captures came from two-thread runs. Candle rejected a
layer-39 package in the layer-38 slot and a 33-position request before
opening checkpoint shards. This two-layer test covers CPU only.
[Windows CPU qualification](D:/Compact_Evidence/candle/runs/qwen4-q8-layers38-39-20261205/verification.json).

### Split GGUF PLE row reader

The CPU reader checks split ordinals and counts, tensor spans, zero-based
PLE placement, and the convolution and IQ4_NL table geometry. It decodes
only requested logical rows in order. The native fixture reproduced the
same reads after an invalid row and rejected a missing part, truncated
table, wrong layer and requests beyond the row or byte bound.

The pinned release places the 128-wide table in shard 2, with 72 packed
bytes per row. All three files passed SHA-256. Candle opened the complete
split on Windows CPU and reproduced four reference FP32 rows bit for bit,
including the last logical row.
[Split receipt](D:/Compact_Evidence/candle/runs/qwen4-q4km-split-intake-20261205/verified-split.json)
and [Windows replay](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-publish-20261205/full-split.log).

`ple::Layer::start_gguf` connects the packed table to the CPU PLE
projection, gating and convolution. It matches the admitted convolution
kernel with the layer weights and converts decoded rows directly to the
layer dtype. The FP32 and BF16 fixtures matched the dense control bit for
bit on prefill, cached decode and reset. An over-budget request left both
caches intact. See the [full GGUF decoder](#forty-block-gguf-cpu-decoder) for the integrated test.
[Windows PLE forward verification](D:/Compact_Evidence/candle/runs/qwen4-packed-ple-forward-20261205/verification.json).

The released zero-based layer 1 now loads its six GGUF PLE weights together
with the IQ4_NL table. The two Q8_0 projections retain 22,282,240 packed
bytes and use ggml-style activation quantization. The stored F32 norm
scales are used directly. The BF16 convolution rounds its dot inputs to
the pinned CPU reference precision.

On identical inputs, the Windows CPU replay matched 96 decoded IQ4_NL
rows bit-for-bit. One-shot prefill, `5+1`, `3+2+1`, and reset each had
maximum absolute PLE delta error `2.3841858e-7` against the pinned ggml
operations. Candle's repeated `5+1` was bit-exact after reset. The isolated
replay peaked at 87.23 MiB of Job memory.
[Released PLE layer proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-weights-20261205/verification.json).

### Released GGUF layer-0 attention

`gguf_gdn::LayerZero` reads just the requested Q8_0 token rows and runs
the released attention hyper-connection and Gated DeltaNet mixer. Its
packed QKV/gate and output weights stay on the CPU in Q8_0. The GGUF
F32 hyper-connection norm accumulates squared values in F64 before
passing the normalized inputs to Q8 activation quantization.

On Windows CPU, all six token rows, standalone mixer outputs, connected
attention residuals and convolution cache snapshots matched pinned
ggml bit-for-bit on one-shot prefill, `5+1`, and `3+2+1`. The connected
recurrent cache max absolute difference was `2.0861626e-7` after
normalizing its layout. Reset replay matched Candle's prior `5+1` output
and caches exactly.
[Windows layer-0 proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-gdn-20261205/verification.json).

### Released GGUF layer-0 MoE and layer-1 PLE

`gguf_prefix::Prefix` runs token IDs through layer 0 and returns the
wide residual after the layer-1 PLE injection. The Windows CPU replay
matched all 48 ordered expert selections and the Q8_0 shared branch
bit-for-bit. Maximum errors against pinned ggml were `3.2782555e-7` for
router weights, `2.2351742e-7` for the routed branch and `2.0861626e-7`
for both the layer-0 residual and the connected PLE output.

For six tokens in one chunk, Candle read 65,470,464 packed bytes for
37 distinct Q4_K experts. The `5+1` and `3+2+1` schedules passed the
same reference checks. The repeated `5+1` was bit-exact after reset,
and an expert or PLE budget refusal preserved the following singleton
output bit-for-bit. The [full-model test](#integrated-gguf-decoder-and-ple) covers all 40 blocks.
[Windows prefix proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-moe-20261205/verification.json).

### Released GGUF recurrent layers 1 and 2

The Windows CPU candidate extends the prefix through two more blocks,
using the same packed weight readers and separate caches. The three
six-token schedules preserved all 48 ordered selections in each block.
On identical incoming rows, both attention residuals and convolution
caches matched pinned ggml bit-for-bit. The recurrent cache errors were
at most `5.9604645e-8`. The connected run reached layer 3, replayed
`5+1` exactly after reset, and recovered an exact singleton after a later
expert-budget refusal. In the initial connected run, the maximum layer-3
input error was `0.0020294935`, and the early layer-2 convolution cache
differed by up to `0.018416345` on `3+2+1`.

The first material growth was in the layer-1 FFN hyper-connection.
Replaying Candle's incoming attention residual in pinned ggml reproduced
seven normalized values that round differently to BF16 relative to ggml's
own incoming residual. Candle and ggml matched the normalized values
exactly on the shared input. Their FFN mix outputs then differed by at
most `1.1920929e-7`. The original comparison established that the
incoming residual difference is amplified at BF16 conversion.
[Windows recurrent prefix receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-recurrent-20261205/verification.json).

The GGUF PLE now uses the reference's F64 reductions for grouped RMSNorm
and the gate dot product. Given identical layer-0 residuals, the PLE
matches through convolution normalization. Its final combined residual
differs by at most `2.9802322e-8` and causes zero BF16 rounding changes
at the following FFN input. Pinned ggml reproduces five such changes
when given the then-current Candle layer-0 FFN residual. That connected
check failed with maximum layer-3 input error `0.0020294972`.

On identical layer-0 attention and normalized FFN inputs, the first
divergence is the BF16 `hc_ffn_down_inject.weight` projection. It
differs in 465 of 1,560 values. A replay of 26 changed values reproduces
both implementations' bits from the distinct AVX2 horizontal sum order.
[PLE and reduction trace](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-bridge-20261205/verification.json).

The GGUF BF16 projections now use the pinned ggml AVX2 reduction order
and retain BF16 weights. All 1,560 layer-0 down-and-inject outputs, the
hyper-connection gate and the resulting FFN input matched bit-for-bit.
The GGUF router reproduced all 1,536 logits, 1,536 probabilities, and
48 ordered expert selections and their weights on the same input.
The routed Q4_K branch still differed by up to `1.4901161e-7` while
the shared branch matched exactly. Across the connected schedules, the
layer-1 FFN input max error fell from `0.00054866076` to `0.000033140182`.
The layer-3 entrance still failed that strict comparison. Its maximum
error was `0.0023314953`.
[Windows BF16 and routing receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-bf16-fold-20261205/verification.json).

The GGUF routed branch now uses the generic CPU Q4_K dot path and ggml
SwiGLU. All 48 selected contributions matched through gate, up,
activation, down and weighting, and all 12,288 routed output values
matched bit-for-bit. Applying the same SiLU to GGUF PLE and the
hyper-connection also matched the layer-0 and PLE residuals exactly.
The connected `6`, `5+1` and `3+2+1` schedules pass at the layer-3
entrance with maximum absolute error `4.7683716e-7`. The largest
recurrent cache error was `7.4505806e-8`. Ordered routing, exact reset
and expert-budget refusal recovery passed.
[Windows CPU parity receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-routed-20261205/verification.json).

### Released GGUF indexed attention at layer 3

The CPU prefix now runs four decoder blocks of the pinned Qwen4-Exp
Q4_K_M split. Layer 3 admits 36,115,456 bytes across 13 projection and norm
spans. It uses Q8_0 main projections, the BF16 indexer and text IMRoPE
with separate main KV, pooled index keys and unpooled tail state.

The Windows CPU replay matched the post-attention and post-MoE residuals
bit-for-bit against pinned ggml on `6`, `5+1` and `3+2+1`. The
largest attention-stage difference was `9.536743e-7`. Selected rows,
pool and tail state, context refusal and exact reset passed. The six-token
trace completes one group of four. The model-free QSA fixture exercises
selection when a completed pool falls outside the token budget.

The earlier connected residual had 2,026 values outside tolerance per
schedule. Feeding Candle and ggml the same input reproduced the FFN mix
exactly. The first difference in retained connected rows was the layer-1
shared expert. Using ggml's SwiGLU and F32 gate dot for GGUF shared experts
removed the upstream difference that crossed BF16 rounding boundaries
at layer 3.
[Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-20261205/verification.json).

### Released GGUF layers 4–7 on Windows CPU

The change published at `3880cc39` extends the pinned Q4_K_M prefix through
three more recurrent blocks and a second indexed-attention block. The replay verified 87 weight spans from the authenticated split
under a 5 GiB Windows CPU Job cap.

On `6`, `5+1` and `3+2+1`, all four attention and MoE residuals, the
ordered expert IDs, and their weights matched pinned ggml. Captured
residuals matched byte-for-byte. Both QSA layers admitted the expected
causal rows, and the examined recurrent, KV, pooled-index and raw-tail
caches replayed bit-for-bit after reset. A layer-7 expert-budget refusal
preserved earlier caches and the exact following singleton output.

The first mismatch on shared layer-4 inputs was the BF16 alpha/beta
projection. The GGUF recurrence now follows ggml's packed BF16 dot,
fused ShortConv tap fold, RMS reduction and F32 state update. That layer-7
checkpoint used fused IMRoPE. The current path rounds its products
separately and preserves positions in the padded masked reduction.
[Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205/verification.json).

#### Prefix context admission and two-QSA rollback

On the local candidate based on `3880cc39`, the prefix checks the chunk
limit and cumulative sequence limit before cloning state or reading weights.
Every QSA uses the same sequence limit. A successful chunk commits position,
caches and charged expert bytes together. Reset clears them together.

Windows optimized CPU tests measured zero attempted embedding, PLE and
expert reads on early refusal. Separate expert-budget failures after
tentative QSA updates at layers 3 and 7 preserved both main KV, index
pool and raw-tail caches, all recurrent state, PLE history and convolution,
position, and the committed counter. Each valid continuation and reset
matched its control. The same three six-token schedules reported zero
maximum absolute error at the layer-7 residual with identical ordered
routing.

The fixed tensor payload is 449,636,864 bytes. Logical cache payload at
six positions is 13,521,928 bytes, and the largest temporary selected-expert
payload was 65,470,464 bytes for one block in one chunk. Packed expert
read totals are recorded by schedule and chunk. The optimized runtime-only
Job peaked at 616 MiB under its 5 GiB cap. One measured run loaded in
3,126 ms, prefilled five tokens in 236 ms and decoded one in 69 ms.
Reset took less than one millisecond at the timer's resolution.
[Admission, timing and memory receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/verification.json).

### Local GGUF layers 8–11 on Windows CPU

The local candidate on `3880cc39` uses the same pinned Q4_K_M split and
existing prefix builder through recurrent layers 8–10 and indexed layer
11. The Windows proof authenticated 87 weight spans and matched ggml for
all 12 new layer/schedule residuals, including ordered expert IDs and
weights. Main KV, index pools and raw tails passed independent comparisons
at 3, 7 and 11. A layer-11 expert-budget refusal after tentative attention
preserved all caches, position and read counters. The valid next token
and reset matched exactly. Early context refusal attempted zero reads.

The fixed tensor payload was 663,199,488 bytes and the six-token logical
cache was 20,135,432 bytes. The largest temporary selected-expert payload
was 65,470,464 bytes. The runtime Job peaked at 863.4 MiB under its 5 GiB
cap. Measured load, five-token prefill and singleton decode took 3,369,
342 and 104 ms. [Windows CPU qualification](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers8-11-20261205/verification.json).

### Authenticated GGUF split handles

`Prefix::open_authenticated` checks the ordered file sizes and SHA-256s
before parsing or loading weights. Embeddings, PLE and routed experts use
those retained files. Windows fixtures passed replacement of both fixture
paths and refusal of concurrent write opens. The authenticated Q4_K_M
prefix matched all three published ggml schedules through block 11.
[Windows proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-authenticated-split-20261205/verification.json).

### Aggregate GGUF CPU memory admission

`Prefix::open_authenticated_with_budget` bounds fixed tensors, both
cache generations and peak workspace before weight loading. The pinned
12-block profile admitted seven sequence positions and a six-token chunk
with a payload plan of 877,155,856 bytes. Its Windows runtime Job peaked
at 833.1 MiB under the 5 GiB cap. All three schedules retained exact
ggml parity and reset. The payload plan leaves process overhead and
caller-retained outputs to the host budget.
[Admission and Windows replay](D:/Compact_Evidence/candle/runs/qwen4-gguf-cpu-memory-20261205/verification.json).

### Forty-block GGUF CPU decoder

The authenticated Q4_K_M prefix matched the pinned ggml reference on
all 84 new block/schedule pairs at layers 12–39, with bit-exact residuals,
expert IDs and routing weights. The earlier pairs also matched, and all
ten QSA cache witnesses passed. Reset reproduced the three runs.
A forced layer-39 expert-budget refusal preserved live caches and
counters, and the following valid token matched its control exactly.

The seven-position, six-token-chunk payload plan required 2,464,754,960
bytes. The parity Job peaked at 2.44 GiB and rollback peaked at 2.54 GiB
under the 5 GiB Windows cap. This profile exercises the decoder output
at block 39. See the bounded text qualification for the separate output-head gate.
[Windows CPU decoder receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-decoder-20261205/verification.json).

### Bounded GGUF CPU prompt-to-answer

The authenticated forty-block decoder, final hyper-connection and packed
Q8_0 vocabulary head matched pinned ggml bit-for-bit on all 18 rows across
the 6, 5+1, and 3+2+1 schedules. The match covers all 4,469,760 logits
and every selected ID. A forced final-head refusal left position and
causal state intact. Retry and reset reproduced the exact reference rows.
The seven-position comparison planned 3,562,286,352 bytes and peaked at
3.08 GiB under the 5 GiB Windows Job cap.

On `5cc3edc6`, “Say OK.” matched 26 publisher tokenizer IDs and all
three pinned ggml decision rows, covering two cached decode steps, EOS
248046 and exact reset. Peak Job memory was 3.12 GiB under 5 GiB.
[CLI proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-cli-qualification-20261205/verification.json).
The earlier CPU profile admitted 31+1 positions and refused 33 before
GGUF reads. [Historical proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-generation-20261205/verification.json).

### Windows CPU GGUF context profile

The pinned Q4_K_M split passed at 32, 128 and 256 positions on the
Ryzen 9 7950X with two Rayon threads and a 5 GiB Windows process Job.
The default 32-position run reproduced the earlier decision logits
byte-for-byte. Each run reproduced the generated tokens and the full
decision-logit digests after reset, with the same packed expert reads.

| Context (prompt + budget) | Load and authentication (s) | Prefill first / warm (s) | Cached decode first / warm (ms) | Job peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 32 (26 + 6) | 17.73 | 4.81 / 4.37 | 234, 232 / 227, 225 | 3.12 |
| 128 (125 + 3) | 17.61 | 20.44 / 19.34 | 237, 228 / 231, 231 | 3.12 |
| 256 (253 + 3) | 17.68 | 43.67 / 42.08 | 253, 260 / 237, 231 | 3.12 |

Warm timings come from replay in the same session after reset. The OS
file cache may already be warm on the first pass. For 256 positions the
payload plan was 3,563,706,384 bytes. The decoder
requested 68.95 GiB of packed routed-expert
payload during prefill and 1.05 GiB during
cached decode. These totals describe requested weight bytes. The OS can
serve those reads from its file cache. Exact reset and readback are
recorded for each case.

The example defaults to 32 positions. Use `--gguf-context 128` or
`--gguf-context 256` with the recorded prompt and generation budget.
A 253-token prompt with four generation positions was refused at the
256-position boundary before GGUF access or logit capture. The 256
positions bound this CPU run. See the [512-position hybrid profile](HYBRID.md) for CUDA.
[Profile inputs](D:/Compact_Evidence/candle/runs/qwen4-gguf-context-20261205/profile-inputs.json) · [Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-context-20261205/verification.json).

### Released QSA selection limit

The pinned layer-11 GGUF component passed 2,044 prefill rows and eight
cached decode rows on Windows CPU. At position 2,052, Candle and ggml
excluded group 104 (IDs 416–419) from the 513 eligible groups. Selected
membership, padding and causal visibility matched on all eight decode
rows. The intermediate ranking order matched on four rows. Candle sorts
selected keys by token position before attention reduction.

Main K/V, pooled keys and the raw key/rotary tail passed their reference
checks. Decode context, projection and attention residual had zero maximum
absolute error. Attempting position 2,053 was refused, and reset cleared
the caches. Prefill selection scratch was 16,768,976 bytes, and the
runtime Job peaked at 555.2 MiB under the 5 GiB cap.
[Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-selection-20261205/verification.json).

### Frozen CPU compression evaluation

The packet separates three calibration prompts, three held-out prompts,
and three retained lifecycle controls. Each new BF16 capture includes every
vocabulary value for each decision (19 decision rows across the six
prompts). The pinned publisher tokenizer independently bound all nine
prompt ID sequences. The lifecycle receipts cover EOS, reset, the
31+1 admission boundary and early refusal above it.

The BF16 teacher passed 1/3 calibration labels and 2/3 held-out labels.
The grader verifies full logits and scores one split at a time. The
held-out gate requires preserving every teacher-correct case and at
least the teacher's total correct count. The pilot requires a teacher
floor of two held-out successes. This packet meets that floor.
[Frozen packet](D:/Compact_Evidence/candle/runs/qwen4-compression-eval-20261205/packet.json), [Verification](D:/Compact_Evidence/candle/runs/qwen4-compression-eval-20261205/verification.json).

Calibration is the default split. For candidate grading, pass the capture
directory, sealed teacher digest and the runner receipt and digest via
`--candidate-receipt` and `--candidate-receipt-sha256`. The runner records
one `candle.qwen4.candidate-run.v1` object with `packet_sha256`, `split`,
`identity`, and `cases` keyed by the case IDs in that split.

- Freeze the identity before the split runs. Record `format` (`q4_k_m`,
  `persisted_q8`, `gsq_rco` or `gsq_rco_ptq1`), `source_tree`, `binary_sha256`, `executable_name`,
  `asset_pins_sha256`, `context_limit`, and `prefill_chunk_tokens`. For
  persisted Q8, include `layer_bytes` for layer 39 alone or layers 38 and
  39 together. Both use 1,114,112 packed bytes per layer. The PTQ1_0 profile
  binds the sidecar digest and layer/expert identity under `ternary_expert`.
- Verify the executable and existing runtime asset pins in the capture
  runner. Hash the exact asset-pin evidence used by that runner. Record
  each case's verified `identity_sha256` using
  `candidate_identity_digest`, plus the SHA-256s of the native log,
  logits, and Job record under `log_sha256`, `logits_sha256`, and
  `job_sha256`. Seal the complete receipt before passing it to the grader.
  The grader compares these observations with the frozen identity and
  reads the actual capture bytes. Source, build and asset attestations
  depend on the trusted capture runner.
- Freeze the selected candidate before running holdout. The trusted
  runner uses the chosen v2 calibration verdict and its SHA-256 to
  emit a selection receipt. New holdout grading takes that selection
  and its SHA-256, plus the original calibration verdict. The grader
  authenticates the packet and calibration verdict and checks the
  holdout runner's candidate identity before opening candidate captures.
  Its v3 verdict records the selection and calibration verdict digests.
- To reproduce an archived verdict, use `--legacy-verdict` and
  `--legacy-verdict-sha256` with its original inputs. Add the original
  candidate runner receipt and digest for v2 and v3 replays. For v3 also
  supply the original selection, its digest and the calibration verdict.
  The replay returns the historical result without a new holdout decision.
  [PTQ1_0 grading details](CPU_ADMISSION.md#ptq1-grading-and-replay).

```powershell
python -B tools/qwen4/eval_packet.py --packet "D:/Compact_Evidence/candle/runs/qwen4-compression-eval-20261205/packet.json" --packet-sha256 86f19a3036ca8764b001e0c7bff6e55278c177affa800463bee8d39d4b258a60
```

After trusted calibration, seal the selected candidate and pass the
selection digest to the holdout grader.

```powershell
$grader = 'tools/qwen4/eval_packet.py'
python -B $grader --packet $packet --packet-sha256 $packetSha --seal-selection `
  --calibration-verdict $calibration --calibration-verdict-sha256 $calibrationSha --output $selection
if ($LASTEXITCODE) { throw 'Could not seal the calibration selection' }
$selectionSha = (Get-FileHash -LiteralPath $selection -Algorithm SHA256).Hash.ToLowerInvariant()
python -B $grader --packet $packet --packet-sha256 $packetSha --split holdout `
  --candidate $captures --teacher-receipt-sha256 $teacherSha `
  --candidate-receipt $runner --candidate-receipt-sha256 $runnerSha `
  --selection $selection --selection-sha256 $selectionSha --calibration-verdict $calibration
```

### Packed CPU compression comparison

The locked calibration comparison used the same Windows example,
tokenizer, four Rayon threads and 5 GiB Job cap for both profiles.
Model bytes include the assets each profile needs. Native time sums
load, prefill and cached decode across the three calibration cases.

| Profile | Correct | Regressions | Native time (s) | Required model (GiB) | Job peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 1/3 | 0 | 68.1 | 30.64 | 3.12 |
| Two-layer Q8_0 | 1/3 | 0 | 469.8 | 105.85 | 3.06 |

Calibration selected Q4_K_M. BF16 and Q4_K_M scored 2/3 on held-out.
Q4_K_M lost the BF16-correct subtraction case and failed the quality gate.
An independent AVX2 GGUF replay with fused ShortConv verified all 40
residuals and all six logit rows on the control. It then reproduced
Candle's incorrect first decision on the 28-token prompt, selecting
token 16 while BF16 selected 22. The same-GGUF full-row difference
reached 6.3371 on the longer prompt. This comparison covers CPU only.
[Comparison receipt](D:/Compact_Evidence/candle/runs/qwen4-compression-comparison-20261205/verification.json)
· [Independent replay](D:/Compact_Evidence/candle/runs/qwen4-heldout-reference-20261205/avx2-control/fma-control/decision-witness/verification.json).

Fresh `5cc3edc6` CPU holdout after the BF16 seal scored 0/4 BF16
and 2/4 Q4_K_M. BF16 missed the teacher floor.
[Fresh verdict and Job proof](D:/Compact_Evidence/candle/runs/qwen4-fresh-quality-20261205/verification.json).
Short-answer arithmetic held-out scored 4/4 BF16 and 4/4 Q4_K_M.
[CPU proof](D:/Compact_Evidence/candle/runs/qwen4-short-answer-quality-20261206/verification.json).

### Sealed short-answer CPU compression comparison

A fresh two-case calibration and four-case holdout used the same
32-position Windows CPU profile, pinned tokenizer, and 5 GiB Job cap.
Both BF16 receipts were sealed before either candidate ran. The executable
was built from runtime tree `8d27b337`, whose runtime source and lock match
published `501c574c`. Candidate runner receipts bind the exact source,
executable, asset pins and capture bytes.

| Profile | Calibration | Holdout | Model inputs (GiB) | Peak Job (GiB) | Load / prefill / decode (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1/2 | 3/4 | 105.842 | 3.053 | 294.4 / 543.0 / 49.3 |
| Persisted Q8 shared down, layers 38 and 39 | 1/2 | 3/4 | 105.846 | 3.059 | 298.4 / 545.7 / 49.9 |
| Q4_K_M | 1/2 | 3/4 | 30.638 | 3.119 | 106.6 / 26.2 / 1.3 |

Times sum six independent process starts. The Q8 profile used 2,228,224
packed projection bytes and still needed all BF16 shards. Both candidates
preserved all three BF16-correct holdout cases. The temperature-choice
case failed for all three profiles. Q4_K_M required the least storage and
time in this packet. The earlier failed holdout still stands at its recorded
profile. The released loader currently admits the pinned Q4_K_M split.
[Teacher seal, verdicts and 18 Windows Jobs](D:/Compact_Evidence/candle/runs/qwen4-admitted-compression-20261206/verification.json).

### Integrated GGUF decoder and PLE

The published `501c574c` build matches all 36 vocabulary rows and 1,440
ordered expert routes against pinned ggml on both the first and reset replays.
It passed zero-read admission, layer-39 refusal and continuation, and refusal
after finite logits. The separate layers 4–7 control passed all three chunk
schedules. The full replay peaked at 3.08 GiB under the 5 GiB cap.
[Exact Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-published-reference-replay-retry-20261206/verification.json).

The bounded generation, context and short-answer holdout receipts use tree
`8d27b337`, whose runtime source and lock match published `501c574c`.
[Replay and proof](GGUF_CPU_REPLAY.md)
· [Bounded Windows qualification](D:/Compact_Evidence/candle/runs/qwen4-scoped-cpu-candidate-win-20261206/closeout.json).

### Sparse attention at the 32-position boundary

A model-free fixture uses asymmetric nonzero Q/K/V with two KV banks and
two distinct queries per bank. Every output bit at visible lengths 31,
32 and 33 matches the independently run, pinned ggml AVX2 reference.
Compared with the 79-test starting Qwen4 suite, it adds detection of swapped
queries within a bank, a wrong key bank, loss of position 32 at length 33,
and missing score scaling. Four other faults already failed the starting
suite. The final source retains only the fixture, and its 80 model-free
Qwen4 tests passed on Windows.
[Oracle, mutation results and native receipts](D:/Compact_Evidence/candle/runs/qwen4-sparse-attention-regression-20261206/native/verification.json).

### GDN recurrence at widths 32 and 33

The Windows CPU fixtures match pinned ggml AVX2 at
`59b716523f1ba73be12a9f0f51eb4c072b7fa523` for all output bits and
recurrent-state bits across two heads and three tokens. The cases cover
full execution and both `1+2` and `2+1` splits, including the intermediate
states. Both widths fail if the body uses separate multiply and add.
Width 33 fails if the tail uses FMA, while width 32 still passes.
The final source contains the fixtures, and all 82 model-free Qwen4
tests passed on Windows.
[Oracle, FMA controls and native receipts](D:/Compact_Evidence/candle/runs/qwen4-gdn-vector-regression-20261206/native/verification.json).

### GSQ-RCO IQ3_XXS split inventory

The ISTA-DASLab `IQ3_XXS` main shard and BF16 n-gram PLE shard at
`0742705378427bf2655f4cfbbfa4cc1a03d37a97` reconcile to 15,537,914,144 and
40,960,917,696 file bytes, respectively. The publisher allocation map agrees
with all 911 main-shard entries. The second shard supplies one additional PLE
table. The required text tensors occupy 56,001,032,704 storage bytes and the
30 optional MTP tensors occupy 486,792,192 bytes. These inventory totals
preceded the later [resident-memory measurement](CPU_ADMISSION.md#bounded-windows-cpu-qualification).
[Publisher files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/0742705378427bf2655f4cfbbfa4cc1a03d37a97).

The original comparison found 577 slots matching the Q4_K_M storage type,
165 other storage changes, and 140 tensors using seven IQ formats. The
completed CPU binder authenticates both files, retains their handles and
uses bounded lazy reads for both lookup tables.
[Per-tensor inventory](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-inventory-20261206/inventory.json).

The [CPU admission plan](CPU_ADMISSION.md) records the role bindings,
full-file checks and bounded tiny fixture.

The capture retains the two exact headers and allocation map. Offline replay
regenerates the same inventory bytes. Use a fresh output file when replaying.

```powershell
python -B tools/qwen4/gguf_inventory.py replay --inputs D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-inventory-20261206/inputs --output path/to/inventory.json
```

### IQ3_XXS routed down-projection block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.8.ffn_down_exps.weight`. The
98-byte block starts at byte 3,864,542,496 of the pinned main shard. The
fixture rejected every prefix from 0 through 97 bytes. Offline preparation
with the retained block regenerated the same native ggml output and codebook.
The result covers block decoding on CPU. [Verification](D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-20261206/verification.json).

### IQ3_XXS packed routed down-projection row on Windows CPU

Expert 0, row 0 of `blk.8.ffn_down_exps.weight` matched pinned ggml's
AVX2/FMA packed dot on all 512 inputs. Both paths consumed the same two
IQ3_XXS weight blocks and the same two Q8_K blocks packed once from the fixed
FP32 activations. The full row matched at `0xbdb11cd4`. The isolated block
controls matched at `0x3dce56ca` and `0xbe3fb9d0`. Summing those separately
rounded block results yields `0xbdb11cd6`, so this fixture detects a change
to the full-row accumulation order. The earlier decode and truncation checks
also passed. [Verification](D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-row-20261206/verification.json).

### IQ3_XXS core CPU import and matmul

The ordinary Candle-core test reads a tiny GGUF with GGML type 18 and
imports its real IQ3_XXS bytes into a packed CPU QTensor. It verifies
256 dequantized values, Q8_K activation bytes for the retained F32
witness, half ties and a zero row, and six matmul outputs across two
columns against pinned ggml. The first row also matches in single-row
decode. GGUF span and shape, nonfinite scale, and all four encoding
entry points have refusal checks. The imported codec is CPU-only.

`python -B -m unittest discover -s tools/qwen4 -p "test_*.py" -v`
now collects the mixed GGUF inventory suite, including the overlap
regression. Newly generated IQ4_XS block receipts use a null expert
field for rank-two weights. The existing calibration-selection tests
verify that changing identity is refused before opening holdout captures.

The newer inventory replay retains all tensor shapes and spans and
moves the ten IQ3_XXS tensors from missing codec to Qwen4 slot mismatch.
The original seven standalone receipts retain their historical identities.

### IQ4_XS and tiny authenticated mixed split

The core CPU importer recognizes GGML type 23 with 136-byte blocks of
256 values. Its offline test replays two real IQ4_XS blocks through
packed matmul and verifies decoded values, output bits, and refusals.
The importer shares the IQ3_XXS CPU storage and activation packing.

The tiny two-part Qwen4 test independently pins both whole files and
matches pinned ggml for BF16 token and PLE rows, a Q6_K head, one selected
IQ3_XXS expert, and a rank-two IQ4_XS projection. It reads both retained
handles after pathname replacement, preserves row order and duplicates,
and refuses bad identities, split ordinals, roles, rows, spans and budgets.
MTP spans are validated during admission and excluded from tensor reads.

Windows CPU measured 6,562 fixture file bytes including replacements,
7,403 logical startup read bytes, and 1,090,630 cumulative requested heap
bytes through the positive test. The cumulative count bounds live heap
buffers without counting Rust test-process overhead outside the measured
interval. The limits were 64 KiB, 128 KiB and 8 MiB respectively.
See the [admission plan and command](CPU_ADMISSION.md#tiny-consuming-check).
Full text parity and the bounded short-answer quality comparison are recorded
in [GSQ-RCO CPU admission](CPU_ADMISSION.md).

### Remaining routed IQ codecs on Windows CPU

The core importer and authenticated Qwen4 routed readers cover IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, and IQ3_S. The two tiny split profiles pin gate,
up, and down storage and geometry separately, and charge the sum of
their selected expert slices. Each codec imports a selected real row,
matches 256 decoded F32 values, and compares the whole dot and each
isolated block against ggml `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
from identical F32 activations. IQ1_M preserves separate AVX2 reduction
lanes for the signed delta and grid sums. The shared Q8_K pack check
binds the 2,048-value activation bytes to the same oracle.

The larger tiny split used 9,856 fixture file bytes, 10,845 startup
read bytes, and about 1.18 MB of cumulative requested heap, within the
64 KiB, 128 KiB and 8 MiB limits. The original IQ3_XXS/IQ4_XS tiny
split remains covered by the same integration test. The inventory replay
reports 577 matching storage slots, 305 slots requiring Qwen4 binding,
and zero required tensors with a missing core CPU codec.
[Admission test and full-profile boundary](CPU_ADMISSION.md#tiny-consuming-check).

### IQ3_S routed down-projection block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.0.ffn_down_exps.weight`. The
110-byte block starts at byte 1,467,880,224 of the pinned main shard and
uses 17 high index bits and 129 negative signs. The fixture rejected
every prefix from 0 through 109 bytes. Offline regeneration reproduced
the block, codebook and native oracle exactly. The proof covers block
decoding. [Verification](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-20261206/verification.json).

### IQ3_S packed routed down-projection row on Windows CPU

Expert 0, row 0 of `blk.0.ffn_down_exps.weight` matched pinned ggml AVX2/FMA
at `0xbe4d7782`. The fixture and reference used both 110-byte IQ3_S blocks
and the same two Q8_K blocks for the 512 input activations. The isolated block
results matched at `0xbe68298e` and `0x3cd59058`. Adding those rounded block
results yields `0xbe4d7783`, which exercises the full-row accumulation order.
Offline replay reproduced the packet byte-for-byte, and the shared dot code
preserved the earlier IQ3_XXS result.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-row-20261206/verification.json).

### IQ2_S routed gate block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.10.ffn_gate_exps.weight`. The
82-byte block starts at byte 4,568,687,392 of the pinned main shard and uses
all four high index selectors. The fixture rejected every prefix from 0
through 81 bytes. Offline replay regenerated the block, codebook and native
oracle exactly, and preserved both prior IQ3 packets.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-20261206/verification.json).

### IQ2_S packed routed gate row on Windows CPU

Expert 0, row 0 of `blk.10.ffn_gate_exps.weight` matched pinned ggml
AVX2/FMA at `0xbf3db586`. Both paths received all eight IQ2_S blocks and
the same packed Q8_K bytes for the 2,048 activations. All eight isolated
block results matched as well. Accumulating the separately rounded block
results in order yields `0xbf3db589`, so this fixture detects that
accumulation-order change. Offline replay reproduced the full packet
byte-for-byte. The IQ3_S and IQ3_XXS parity fixtures remained green after
sharing the accumulation code.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-row-20261206/verification.json).

### IQ2_XXS routed gate block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.0.ffn_gate_exps.weight`. The
66-byte block starts at byte 1,584,337,696 of the pinned main shard. Fifteen
of its octets reconstruct a negative eighth sign from the seven stored bits.
The fixture rejected every prefix from 0 through 65 bytes. Offline replay
reproduced the oracle and retained input bytes exactly and preserved the
earlier IQ2_S and IQ3 packets.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-20261206/verification.json).

### IQ2_XXS packed routed gate row on Windows CPU

Expert 0, row 0 of `blk.0.ffn_gate_exps.weight` matched pinned ggml
AVX2/FMA at `0xbec37b0f`. Both paths used all eight IQ2_XXS blocks and
the same packed Q8_K bytes for 2,048 activations. The eight isolated block
results matched. Accumulating the separately rounded blocks in order
yields `0xbec37b0a`, which exercises the full-row accumulation order.
Offline replay reproduced the new packet and the three earlier packed
row packets byte-for-byte.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-row-20261206/verification.json).

### IQ2_XS routed gate block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.12.ffn_gate_exps.weight`. The
74-byte block starts at byte 5,188,424,224 of the pinned main shard. It
uses 14 upper-half codebook indices and reconstructs 17 negative eighth
signs. The fixture rejected every prefix from 0 through 73 bytes. Offline
replay reproduced the packet and all four previous block fixtures
byte-for-byte.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-20261206/verification.json).

### IQ2_XS packed routed gate row on Windows CPU

Expert 0, row 0 of `blk.12.ffn_gate_exps.weight` matched pinned ggml
AVX2/FMA at `0xbf8beba2`. Both paths used all eight IQ2_XS blocks and the
same packed Q8_K bytes for 2,048 activations. All eight isolated block
results matched. Adding those separately rounded results in block order
yields `0xbf8beba1`, which exercises the full-row accumulation order.
Offline replay reproduced this packet and all four earlier packed row
packets byte-for-byte.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-row-20261206/verification.json).

### IQ1_M routed gate block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for expert 0, row 0, block 0 of `blk.1.ffn_gate_exps.weight`. The
56-byte block starts at byte 1,827,096,096 of the pinned main shard and
exercises the split FP16 scale, high codebook indices, and both grid
shifts. The fixture rejected every prefix from 0 through 55 bytes.
Offline replay reproduced this packet and all five prior block packets
byte-for-byte.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq1-m-20261206/verification.json).

### IQ1_M packed routed gate row on Windows CPU

Expert 0, row 0 of `blk.1.ffn_gate_exps.weight` matched pinned ggml
AVX2/FMA at `0xbd1cc108`. Both paths used all eight IQ1_M blocks and the
same packed Q8_K bytes for 2,048 activations. All eight isolated block
results also matched. Accumulating those separately rounded block results
in order yields `0xbd1cc160`, so the fixture exercises the full-row
accumulation order. Offline replay reproduced this packet and all five
earlier packed-row packets byte-for-byte. The five earlier packed-row
test suites also passed with the shared Q8_K input and reduction helpers.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq1-m-row-20261206/verification.json).

### IQ4_XS QKV gate block on Windows CPU

The standalone Rust fixture matched all 256 FP32 bit patterns from pinned
ggml for row 0, block 0 of `blk.1.attn_qkv_gate.weight`. The 136-byte
block starts at byte 1,743,406,624 of the pinned main shard. It exercises
all 16 codebook entries and both signs of the six-bit group scale. The
fixture rejected every prefix from 0 through 135 bytes. Offline replay
reproduced all seven standalone block packets byte-for-byte. This gives
single-block CPU decode coverage for the seven missing codecs identified
in the [mixed-format inventory](#gsq-rco-iq3_xxs-split-inventory).
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-20261206/verification.json).

### IQ4_XS packed QKV gate row on Windows CPU

Row 0 of `blk.1.attn_qkv_gate.weight` matched pinned ggml AVX2/FMA at
`0x3f2c9840`. Both paths used all eight IQ4_XS blocks and the same packed
Q8_K bytes for 2,048 activations. All eight isolated block results matched.
Adding those separately rounded results in block order yields
`0x3f2c9842`, so this fixture exercises the full-row accumulation order.
Offline replay reproduced all seven packed-row packets byte-for-byte.
The seven codecs identified by the mixed-format inventory now have
standalone Windows CPU block and packed-row parity fixtures.
[Verification](D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-row-20261206/verification.json).

### Complete GSQ-RCO CPU slot binding

`gguf_text::Model::open_gsq_rco` binds the pinned split to all 40 text
blocks. The model-free Windows replay verified 882 required slots and all 30
MTP spans against the retained headers. The inventory replay reproduced the
compiled slot map exactly, including the 305 storage differences from
Q4_K_M.
[Admission and replay](CPU_ADMISSION.md#full-profile-header-replay) ·
[Native receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-full-binding-20261207/verification.json).

### Pinned GSQ-RCO Windows CPU parity

The verified IQ3_XXS and BF16 PLE pair passed full logits and routing parity
at 5+1, 3+2+1 and 30 positions after correcting Q6_K's compatible CPU dot
dispatch. All 10,429,440 logits and 1,680 route rows were exact. Reset
reproduced the cache and result bits, and Candle peaked at 2.22 GiB of working
set.
[Qualified scope](CPU_ADMISSION.md#bounded-windows-cpu-qualification) ·
[CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-cpu-20261207/verification.json).

### Sealed GSQ-RCO CPU quality comparison

GSQ-RCO passed the frozen short-answer quality gate at 1/2 calibration and
3/4 holdout. It preserved every BF16-correct holdout and matched all 12
decision tokens from both the BF16 teacher and frozen Q4_K_M verdict.
The 52.62 GiB GSQ-RCO pair peaked at 2.26 GiB Job commit. Q4_K_M used
30.64 GiB on disk and peaked at 3.12 GiB. The GSQ-RCO calibration seal
preceded its holdout runs. [Results and scope](CPU_ADMISSION.md#sealed-short-answer-quality).

### Expert 103 sealed CPU quality

The [frozen Windows CPU grade](CPU_ADMISSION.md#expert-103-sealed-cpu-quality) records the control, holdouts and measured memory limit.

### Ternary routed-down row on Windows CPU

Layer 39, expert 90, row 0 passed the independent Prism PTQ1_0 encoder and
decoder comparison on the pinned publisher BF16 row and decode activation.
The routed-down `QTensor` produced the exact packed dot and held 112 weight
bytes compared with 1,024 BF16 bytes. [Row proof and replay](CPU_ADMISSION.md#single-routed-down-ternary-row).

### Authenticated ternary expert on Windows CPU

The pinned GSQ-RCO parent with the layer-39, expert-90 PTQ1_0 sidecar
matched all 240 retained route rows and weights. The first five tokens
preserved parent logits with zero sidecar dispatches. The sixth naturally
selected expert 90 and used the packed sidecar once. Exact reset and context
refusal passed within a 5 GiB Job, with 2.24 GiB peak commit. The
[binding and residency receipt](CPU_ADMISSION.md#authenticated-layer-39-ternary-expert)
qualifies consumption. The six-case [quality regression](CPU_ADMISSION.md#frozen-six-case-sidecar-regression)
matched BF16 and GSQ-RCO at 1/2 calibration and 3/4 on the known holdout.
The sidecar matched all 12 GSQ-RCO decision-logit rows byte-for-byte and
dispatched five times during prefill across four cases. A separate
[fresh decode-hit grade](CPU_ADMISSION.md#fresh-natural-decode-hit-quality)
passed two literal-copy cases with one natural sidecar decode dispatch each.
BF16 passed the decode-miss control that both GSQ-RCO profiles missed.

## Reproduction

Run the pinned Q4_K_M split with the pinned tokenizer and chat template:

```powershell
cargo run --release --locked --offline -p candle-examples --example qwen4 -- --gguf-dir "D:/Models/Qwen4-35B-A3B/gguf/06c1bf24df22f0045948928730f4ac8169a81f30/Q4_K_M" --inputs "path/to/pinned/intake" --vocab "path/to/tiktoken.model" --prompt "Say OK." --max-new-tokens 5 --verify-reset
```

From the repository root, with an explicitly chosen input directory:

```text
python tools/qwen4/intake.py fetch --input-dir artifacts/qwen4/inputs
python tools/qwen4/intake.py verify --input-dir artifacts/qwen4/inputs --output-dir artifacts/qwen4/replay-audit
python tools/qwen4/ngram_oracle.py --source-dir artifacts/qwen4/inputs/reference --checkpoint-dir artifacts/qwen4/inputs/checkpoint --output artifacts/qwen4/reproduced-ngram.json
python -m unittest discover -s tools/qwen4 -p "test_*.py" -v
```

`fetch` downloads metadata, reference source text, headers and the allowed I64
buffers only. A complete cached tree is reusable without network. Changed
existing bytes are rejected, including competing writes that appear during
intake. Choose a new evidence directory for different inputs. The oracle
executes only the selected integer helpers after
the complete source file passes its pinned hash check. Its proof boundary says
that checkpoint payloads were not compared **inside that generator**; the
separate intake and fixture tests perform the actual constant comparison.

Native component checks

```text
cargo fmt --all -- --check
cargo test --locked --offline -p candle-transformers qwen4 --lib
cargo check --locked --offline -p candle-transformers
pwsh -NoProfile -File scripts/lfm2-vl/verify-summary-bank.ps1
bash scripts/verify-fork-overlays.sh --rolling-baseline 4ceed120d82f6b1334099e3cfc1e5bb80abe9dda
git diff --check
```

Missing offline dependencies remain a reported gate failure. CPU/GPU model
execution starts only after its implementation, finite input profile and
reference fixtures exist. This queue does not consume another experiment's
sealed execution allowance or rewrite earlier LFM/Qwen receipts.

---
AI-edited: 2026-12-16T05:10:37-05:00 | agent=Codex/root | task=work | change=link bounded Q8 and resident CUDA results
AI-edited: 2026-12-19T14:42:26-05:00 | agent=Codex/root | task=cleanup | change=bind current timing gate and completed isolation evidence
AI-edited: 2026-12-19T17:29:41-05:00 | agent=Codex/root | task=resident-prefill-closeout | change=record exact six paired wins and 12-case boundary
AI-edited: 2026-12-19T18:42:29-05:00 | agent=Codex/root | task=cuda-dense-prefill | change=record profile, three timing wins and separate suite numerical proof
AI-edited: 2026-12-19T19:25:25-05:00 | agent=Codex/root | task=qwen4-joined-experts | change=record scoped transfer and parity proof
AI-edited: 2026-12-19T20:02:58-05:00 | agent=Codex/root | task=qwen4-residual-waits | change=record workspace reuse, packed PLE and exact replay
AI-edited: 2026-12-19T20:27:59-05:00 | agent=Codex/root | task=qwen4-attention-reuse | change=record exact GPU GDN/QSA input handoff and replay proof
AI-edited: 2026-12-19T21:18:25-05:00 | agent=Codex/root | task=qwen4-host-waits | change=retain Nsight attribution, grouped readback and exact RMS proof
AI-edited: 2026-12-20T01:18:56-05:00 | agent=Codex/root | task=resident-cuda-publication | change=scope verified CUDA progress, tighten GDN geometry and trim outstanding work
AI-edited: 2026-12-20T18:16:49Z | agent=Codex/root | task=manim-decision-live | change=record verified one-shot positive holdout and remaining gates
AI-edited: 2026-12-20T18:53:25Z | agent=Codex/root | task=steel-browser-hold-live | change=retain original citation failure and verify zero tool dispatch/reset
AI-edited: 2026-12-26T23:41:26-05:00 | agent=Codex/root | task=docs | change=distinguish model-free dual release from worker coverage

---
AI-edited: 2026-12-27T00:07:37-05:00 | agent=Codex/root | task=docs | change=record prelaunch VRAM refusal and passive LTS check

---
AI-edited: 2026-12-27T00:14:44-05:00 | agent=Codex/root | task=docs | change=record second prelaunch VRAM refusal and LTS admission

---
AI-edited: 2026-12-27T00:27:13-05:00 | agent=Codex/root | task=docs | change=record v3 shared admission and retained checkpoint replay

---
AI-edited: 2026-12-27T00:34:13-05:00 | agent=Codex/root | task=docs | change=record shared process refusal and observer cleanup

---
AI-edited: 2026-12-27T00:39:01-05:00 | agent=Codex/root | task=docs | change=record post-hash process arrival and verified teardown

---
AI-edited: 2026-12-27T00:49:04-05:00 | agent=Codex/root | task=docs | change=document transient process evidence and single-use refusal

---
AI-edited: 2026-12-27T01:04:31-05:00 | agent=Codex/root | task=docs | change=record scoped Chromium admission and verified shared worker copy drain

---
AI-edited: 2026-12-27T01:51:11-05:00 | agent=Codex/root | task=docs | change=reconcile retained GDN layout traffic separately from payload

---
AI-edited: 2026-12-27T02:04:59-05:00 | agent=Codex/root | task=docs | change=record the formal recovery postflight and zero timed launches

---
AI-edited: 2026-12-27T08:00:05-05:00 | agent=Codex/root | task=docs | change=document worker memory checks, retained departure and WDDM refusal

---
AI-edited: 2026-12-27T08:12:42-05:00 | agent=Codex/root | task=docs | change=record live shared worker memory release and strict timing exclusion

---
AI-edited: 2026-12-27T08:36:37-05:00 | agent=Codex/root | task=docs | change=separate shared desktop scheduling from profiled decode costs

---
AI-edited: 2026-12-27T10:35:10-05:00 | agent=Codex/root | task=docs | change=record optional graph dispatch, both timing clocks and exact shared result

---
AI-edited: 2026-12-28T00:22:22-05:00 | agent=Codex/root | task=docs | change=record the per-queue timestamp check and separate passive refusal

---
AI-edited: 2026-12-28T12:58:02-05:00 | agent=Codex/root | task=docs | change=separate saved-report replay from independent Windows copy timing

---
AI-edited: 2026-12-28T21:34:49-05:00 | agent=Codex/root | task=work | change=isolate absent CUDA execution states and incomplete HAGS log coverage

---
AI-edited: 2026-12-29T15:57:44Z | agent=Codex/root | task=closeout | change=park the runtime and distinguish pre-capture tests from later plan checks
