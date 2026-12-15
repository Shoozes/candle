# Qwen4 GGUF text on Windows CPU and hybrid CUDA

Use the authenticated Q4_K_M three-part directory or the GSQ-RCO directory
containing the text file and its BF16 n-gram table. The [source pins](SOURCES.md)
and [CPU profile](CPU_ADMISSION.md) identify the assets. CPU is the default.
The CUDA build accepts either base GGUF. BF16, persisted shared-down Q8
and routed PTQ1_0 sidecars remain CPU profiles.

For GSQ-RCO on a 24 GiB RTX 4090, see the separate
[resident expert profile](RESIDENT_CUDA.md). It uses a larger Windows Job
and supports multiple independent requests from one model load. The
5 GiB limit and placement description below apply to the original
`--device cuda` profile without `--gguf-resident-experts`.

## Run

Use the pinned MSVC environment in [CPU replay](GGUF_CPU_REPLAY.md) with CUDA
13.3 and SM 89 for the RTX 4090. Use the current source in the original
checkout. The example uses local asset paths and a fresh output directory.
The Windows Job bounds runtime memory to 5 GiB with 7 GiB free at admission.
Keep the selected MSVC environment when NVCC starts. Allowing it to select
the default newer installation changed the compiler during the first build.

```powershell
$evidence = 'D:/Compact_Evidence/candle/runs'
$inputs = "$evidence/qwen4-ple-bootstrap-20261204/delivery/inputs"
$vocab = "$evidence/qwen4-cpu-tokenizer-20261204/tiktoken.model"
$split = 'D:/Models/Qwen4-35B-A3B/gguf/06c1bf24df22f0045948928730f4ac8169a81f30/Q4_K_M'
$runner = "$evidence/qwen38-27b-text-preflight-20261127/artifacts/windows_job_runner.py"
if ((Get-FileHash -LiteralPath $runner).Hash -ne '6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9') {
    throw 'Pinned Job runner changed'
}
$output = New-Item -ItemType Directory -Path "$evidence/qwen4-local-$([Guid]::NewGuid().ToString('N'))"
$report = Join-Path $output 'answer.job.json'
$logits = Join-Path $output 'answer.f32'
$env:NVCC_CCBIN = Join-Path $env:VCToolsInstallDir 'bin/Hostx64/x64'
$env:NVCC_PREPEND_FLAGS = '--use-local-env'
$env:CUDA_COMPUTE_CAP = '89'
$env:CUDAFORGE_THREADS = '2'
cargo build --locked --offline --release -j 2 -p candle-examples --example qwen4 --features cuda
if ($LASTEXITCODE) { throw 'CUDA build failed' }
$env:RAYON_NUM_THREADS = '8'
$env:CUDA_VISIBLE_DEVICES = '0'
$exe = 'target/release/examples/qwen4.exe'
& python -B $runner --bounded --timeout-seconds 3600 --job-memory-bytes 5368709120 --minimum-available-memory-bytes 7516192768 --active-process-limit 8 --report $report -- $exe --device cuda --inputs $inputs --vocab $vocab --gguf-dir $split --gguf-context 512 --max-new-tokens 32 --prompt 'List the first ten squares.' --verify-reset --record-logits $logits
if ($LASTEXITCODE) { throw 'Qwen4 generation failed' }
```

For the mixed profile, set `$split` to
`D:/Models/Qwen4-35B-A3B/gguf/0742705378427bf2655f4cfbbfa4cc1a03d37a97/GSQ-RCO`
and add `--gguf-gsq-rco`. Use `--device cpu` to compare.
A CPU build needs no CUDA libraries. A requested GPU error ends the run.

## What moves to the GPU

Call `gguf_text::Model::into_hybrid_cuda` before starting the session.
The device retains packed gate, up and down weights for all 40 shared
experts plus the vocabulary head. The latter is Q8_0 for Q4_K_M and Q6_K
for GSQ-RCO. PLE row hashing, history update and short convolution also
execute on CUDA. The CPU retains the PLE table, activation and residual
order, attention, GDN, routing, routed experts and committed session state.
A failed downstream operation discards proposed cache changes.

`Session::cuda_stats` counts actual completed operations across the model
lifetime, including discarded work. The CLI reports the first generation
and the cumulative total after optional reset. Payload bytes exclude driver
bookkeeping. Packed residency, sampled device memory and Windows Job peak
measure different things.

## Measured profile

The original [49 Job records](D:/Compact_Evidence/candle/runs/qwen4-hybrid-20261211/verification.json)
cover the local build based on `616a06fb`. The publication candidate excludes
independent changes to the shared Q8 kernels and GGUF reader. The
[publication checks](D:/Compact_Evidence/candle/runs/qwen4-hybrid-publish-20261211/publication-closeout.json)
identify the clean tree and its separate replay against the original CPU
digests. Timings below belong to the original build.

On the Windows RTX 4090 host, each format matched its own CPU run.
For the forced 512-position sequence the combined digest covers all
248,320 F32 logits per position and eight ordered expert IDs and weights
per block. The 6- and 30-token rows also matched pinned ggml directly.
The long sequence uses the CPU result as its reference. Both models
refused position 513 without reading another expert or changing the cache.

For natural generation, the 480-token prompt requested the numbers from
1 to 100 with a 32-token cutoff. Both devices stopped at the budget and
returned the same partial sequence for each format. The short prompt
produced `OK.` and EOS. Reset reproduced the decision rows exactly.

| Format | Backend | First prefill (s) | Reset prefill (s) | First median decode (ms) | Peak Job (GiB) | Sampled GPU delta (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | CPU | 58.617 | 56.525 | 265 | 3.12 | — |
| Q4_K_M | Hybrid | 56.741 | 53.639 | 272 | 3.90 | 1075 |
| GSQ-RCO | CPU | 187.650 | 189.362 | 522 | 2.26 | — |
| GSQ-RCO | Hybrid | 185.759 | 212.196 | 522 | 3.04 | 1002 |

The table describes one 480+32 pair per format at eight Rayon threads.
Prefill excludes authentication. Decode covers 31 cached forwards.
The sampled GPU delta is the largest observed drop in device-wide free
memory at half-second intervals. Two seconds after exit, free memory
was within 256 MiB of its starting value or higher. Other desktop activity
can affect these readings. Use the measured CPU path as the default.

The 127 chunks in each first pass completed 15,240 shared projections,
127 PLE hashes, 127 short convolutions and 127 vocabulary projections.
Q4_K_M retained 674,037,760 packed device bytes and GSQ-RCO retained
550,871,040. Each transferred 451,819,228 additional bytes to the GPU
and returned 775,543,672 bytes. The verifier derives these counts from
the pinned geometry, including the history and filter taps.
See the [local receipt](D:/Compact_Evidence/candle/runs/qwen4-hybrid-20261211/verification.json)
for the source digests, per-run commands, route digests and cleanup.

## Optimization baseline

The original 480+32 captures report the same packed expert reads for CPU
and hybrid within each format. Divide decode bytes by 31 cached forwards
to get the per-step cost. The final selection needs no extra forward.

| Format | Prefill bytes | Decode bytes | MiB per cached forward |
| --- | ---: | ---: | ---: |
| Q4_K_M | 139,034,492,928 | 17,553,162,240 | 540 |
| GSQ-RCO | 91,214,479,360 | 11,730,550,784 | 360.875 |

`Layer::load_experts` deduplicates IDs within each layer and chunk. The
counters describe logical reads that may hit the Windows file cache.
They cannot tell us how much time a cache would save across chunks.

The original hybrid run used 32 of the 511 vocabulary rows transferred
in this case. Dropping the other 479 rows would avoid 475,781,120 bytes of
readback at 248,320 F32 values per row. Sharing one gate/up upload across
each pair would avoid another 167,444,480 upload bytes at 2,048 F32
values per row across 40 layers. These are calculated opportunities.
See the [IQ3_S result](#iq3_s-quartet-unpacking) for the completed measurement.

The routed IQ experts run in parallel and reduce in router order. At
eight Rayon threads, first CPU prefill for the same 26-token GSQ-RCO
prompt took 32.175 s on the original binary and 11.521 s after the change.
Warm replay took 31.096 s and 10.293 s. All decision logits matched.
This single comparison does not establish a general speedup. The hybrid
runs show no consistent decode advantage.

### Decision-only CPU vocabulary projection

For CPU generation on both authenticated GGUF profiles, run the CPU
example above with `--gguf-context 512 --max-new-tokens 32 --verify-reset`.
The new path is automatic. The Q4_K_M expert cache remains opt-in.
Every prompt token still runs through all 40 blocks and the output mixer.
Each mixed row must be finite. Only the final prompt row and subsequent
decode rows need vocabulary logits. Each projected row must be finite
before the decision observer runs. A failed decision leaves the session
at the preceding committed chunk, including expert cache and counters.

`Session::output_projection_stats` and `gguf_profile.output_projection`
count successful projection calls, rows and tensor bytes since reset.
The 480+32 case forwards 511 positions. Generation now projects 32 rows
in 32 calls, consuming 262,144 input bytes and producing 31,784,960
logit bytes per pass. The previous full projection would produce
507,566,080 bytes in 127 calls. The difference is 479 rows and
475,781,120 bytes of logical F32 output. Peak process memory, disk reads
and GPU transfers are separate measures.

The [Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-prefill-head-064f5dc0-20261211/verification.json)
binds the original checkout based on `064f5dc0`, two local release binaries,
eight Rayon threads, the frozen counting prompt and a 5 GiB Job per run.
Each optimized case matched its profile's frozen 32 decision rows
byte-for-byte, including all 248,320 logits per decision. IDs, text,
stop reason and routed payload reads matched. Reset reproduced the answer,
logit digests and counters. Values below are first pass / reset replay,
excluding authentication, logit recording and the reset operation.

| Profile | Output | Prefill (s) | 31 decode steps (s) | Generation (s) | Peak Job (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | Full | 62.740 / 59.459 | 8.437 / 8.483 | 71.177 / 67.942 | 3.12 |
| Q4_K_M | Decision | 61.017 / 56.870 | 7.904 / 8.189 | 68.921 / 65.059 | 3.12 |
| Q4_K_M with cache | Full | 52.861 / 55.303 | 7.732 / 7.959 | 60.593 / 63.262 | 4.41 |
| Q4_K_M with cache | Decision | 58.668 / 49.842 | 8.808 / 7.864 | 67.476 / 57.706 | 4.40 |
| GSQ-RCO | Full | 301.109 / 304.189 | 20.730 / 23.979 | 321.839 / 328.168 | 2.26 |
| GSQ-RCO | Decision | 199.081 / 253.429 | 16.731 / 23.512 | 215.812 / 276.941 | 2.26 |

The full Q4_K_M rows use the retained cache trial. We ran the full GSQ-RCO
baseline with the same earlier executable. Compilation overlapped part of
that baseline. The optimized runs were sequential after compilation.
Shared host activity and file caching can change timings substantially.
These measurements establish the projection reduction and numerical
parity. A controlled latency comparison would need interleaved runs.

Direct `forward` and trace calls still project every row. Both profiles
matched the 6- and 30-token ggml references. The 512-position traces each
reported 128 calls and 508,559,360 output bytes, matching the frozen
digest over full logits and ordered routing IDs and weights. Both
rejected position 513 without another read or state change. That hybrid
baseline used full projections.

### Decision-only hybrid candidate

The GGUF session now selects the same decision row before either packed
head. It still checks all mixer rows for finite values. The last row of a
multi-token chunk is copied into its own storage. A contiguous slice can
still share the full mixer buffer, and `Tensor::to_device` copies the backing
storage. The storage test checks the offset, length and exact values.

The [CPU candidate receipt](D:/Compact_Evidence/candle/runs/qwen4-hybrid-decision-064f5dc0-20261211/verification.json)
binds both frozen CPU profiles with the expert cache off. Each matched
its 6- and 30-token ggml rows, 512-position logits and ordered routing
digest, and 32 frozen decision rows after 480 prompt tokens. Reset,
observer refusal and the position-513 guard passed. For paired replay
use the `optimized-q4` and `optimized-gsq` stems in that directory.
The 480+32 Windows Jobs peaked at 3.12 and 2.26 GiB respectively.
The [RTX 4090 qualification](D:/Compact_Evidence/candle/runs/qwen4-decision-projection-4090-3f05d669-20261212/verification.json) at `3f05d669` reproduced
the full 512-position trace and the 480+32 decision logits for each
format. Both runs reset exactly and released their Windows Job and GPU
allocations. The expert cache was off.

| Profile | CUDA Job peak (GiB) | Free VRAM before / minimum / after (MiB) |
| --- | ---: | ---: |
| Q4_K_M | 3.90 | 23,156 / 22,008 / 23,148 |
| GSQ-RCO | 3.03 | 23,150 / 22,065 / 23,160 |

For the scoped publication build, use the [clean CPU replay](D:/Compact_Evidence/candle/runs/qwen4-gguf-optimization-publish-064f5dc0-20261211/clean-proof.json).
It excludes unrelated local changes to shared quantization code.
Use the CPU stems from that directory for the next paired check when
the recorded inputs match. Keep the expert cache off for both profiles.

For 480+32, expect 127 decoder chunks, 15,240 shared projections, 127
PLE hashes and convolutions, and 32 one-row head calls per pass. The
expected input saving is 3,923,968 bytes. The expected readback saving
is 475,781,120 bytes. Totals below include one weight upload even after
reset. Both RTX 4090 runs at `3f05d669` matched these totals.

| Profile | First upload bytes | Cumulative upload bytes | First download bytes | Cumulative download bytes |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 1,121,933,020 | 1,569,828,280 | 299,762,552 | 599,525,104 |
| GSQ-RCO | 998,766,300 | 1,446,661,560 | 299,762,552 | 599,525,104 |

The forced 512-position trace keeps 128 full head calls. The short control
also checks that a refused sixth-token decision leaves five committed
positions. Completed device work includes the refused decision. Committed
session counters exclude it.

### Repeated CPU and hybrid timing

At `3f05d669`, three alternating CPU/hybrid pairs per format used the
frozen cache-off 480+32 case, eight Rayon threads, and 5 GiB. All matched
the retained CPU result and reset exactly. Hybrid took a median
2.66 s longer on Q4_K_M and 65.73 s longer on GSQ-RCO across the matched
pairs. The [timing receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-controlled-timing-3f05d669-20261212/verification.json)
retains individual timings, reset and transfer data. The study excluded
legs that overlapped compilation.

### Shared gate/up input upload

The local candidate tree `cad9ea533b6d74b1a487bf3d9fdf0d855b8f0c3e` at `3f05d669` shares one compact F32
input between the two packed shared-expert projections. Both 480+32
replays recorded 5,080 uploads per pass and saved 167,444,480 upload
bytes per pass. Output transfers, 15,240 shared projections, PLE and
the 32 decision rows matched the qualified build. Both 512-position
traces, reset and refusal rollback matched the frozen results. Each
Job stayed within 5 GiB, and CUDA allocations were released.

| Profile | First uploaded bytes | Total with reset replay |
| --- | ---: | ---: |
| Q4_K_M | 954,488,540 | 1,234,939,320 |
| GSQ-RCO | 831,321,820 | 1,111,772,600 |

The RTX 4090 timing comparison uses the prior three-run median and
the candidate's first and reset replay. The builds ran in separate
windows. Treat the measured times as descriptive.

| Profile | Pass | Baseline prefill (s) | Candidate prefill (s) | Baseline cached step (ms) | Candidate cached step (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | First | 56.87 | 56.84 | 314 | 314 |
| Q4_K_M | Reset replay | 57.40 | 55.59 | 307 | 315 |
| GSQ-RCO | First | 192.01 | 191.17 | 584 | 541 |
| GSQ-RCO | Reset replay | 183.95 | 197.41 | 564 | 511 |

[Candidate proof](D:/Compact_Evidence/candle/runs/qwen4-gate-up-3f05d669-20261212/verification.json).

### Same-binary CUDA placement study

The [Windows placement study](D:/Compact_Evidence/candle/runs/qwen4-hybrid-placement-a24f35a8-20261212-02/isolation.json)
uses one release test executable over a24f35a8, eight Rayon threads, the
frozen 480+32 workload, and the expert cache off. Each cell is one first
pass in seconds, with the model already admitted. It is a placement
comparison within this test executable. The earlier CLI timings retain
their original build and workload bindings.

| Format | CPU | CUDA head | CUDA shared experts | CUDA PLE | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 68.11 | 67.18 | 68.06 | 68.15 | 67.65 |
| GSQ-RCO | 267.46 | 266.29 | 267.25 | 267.90 | 266.60 |

Every run reproduced all 32 decision rows and generated IDs. The
instrumented GSQ-RCO CPU and hybrid controls also matched the ordered
route digest. Routed compute took 104.50 and 104.75 seconds of prefill
respectively. Routed reads took 15.95 and 15.92 seconds. Routed setup took
10.58 and 10.45 seconds. All Jobs released their process trees and the
CUDA legs restored device memory within the established 256 MiB bound.

A separate [Nsight timeline](D:/Compact_Evidence/candle/runs/qwen4-hybrid-placement-a24f35a8-20261212-01/nsys-proof.json)
of the published GSQ-RCO hybrid runtime matched the retained 32 decision
rows. It measured 0.241 seconds of CUDA kernels, 0.087 seconds of device
copies and 1.575 seconds summed across host CUDA API calls. These totals
measure different activities and can overlap. The 65.73-second gap from
the earlier CLI comparison did not reproduce in the same-binary study.
CPU remains the default.

The [routed-IQ scheduling trial](D:/Compact_Evidence/candle/runs/qwen4-iq-chunk-a24f35a8-20261212-01/performance-verdict.json)
tested scheduling across prompt rows while preserving each row's ordered
reduction. The three alternating GSQ-RCO hybrid pairs moved median
generation from 265.19 to 261.11 seconds, a 1.54% gain. All three candidate
legs reproduced all 32 decision rows and cleared session state at reset.
The speed gate rejected the candidate. The published runtime remains the
reference.

### IQ3_S profiling and packed-dot trial

Reclassified the retained GSQ-RCO CPU trace by the three routed bank
codecs of each layer. Layers using IQ3_S for all three projections
accounted for 51.35 of 91.97 seconds of routed prefill compute on the
first pass and 46.13 of 82.30 seconds on reset replay. These are layer
times, including scheduling and reduction. Mixed layers remain unassigned
to individual codecs. [Retained trace](D:/Compact_Evidence/candle/runs/qwen4-expert-reuse-064f5dc0-20261211/reuse-gsq.log).

An isolated AVX2 multiply-and-sum prototype matched pinned ggml for the
complete IQ3_S row and both component blocks. Across five alternating
pairs of 200,000 row calls, median time rose from 134.52 to 144.57 ms.
The prototype stopped at the row speed gate. The
[quartet-unpacking trial](#iq3_s-quartet-unpacking) followed with codebook
lookup and sign unpacking. [Fixture and timing logs](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-simd-a24f35a8-20261212-01).

### IQ3_S quartet unpacking

The selected decoder resolves each four-value codebook entry once and
applies the original signs and scales. The packed dot keeps its integer
accumulation, FMA order and final reduction. Both candidates passed
the pinned ggml row and block checks, the 49-row sample, and all 512
codebook entries by 16 sign masks. The selected variant moved median
packed-row screen time from 99.54 to 47.07 ms across five alternating
pairs. [Screen](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-unpack-a24f35a8-20261212-01/screen.log).

On the frozen GSQ-RCO workload, three clean CPU pairs moved median
generation from 206.11 to 180.73 seconds, a 12.31% reduction. Q4_K_M
stayed within the 3% regression bound, with median cached decode 2.70%
slower in this comparison. The 512-position CPU digest matched the
pinned logits and ordered routes. Context refusal, rollback and reset
passed, and the separately frozen museum prompt repeated the scalar
logits, generation and ordered routes. The RTX 4090 replay matched
the frozen result and released its Job and device memory.
[Timing](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-unpack-a24f35a8-20261212-01/speed-verdict.json) ·
[CPU forced replay](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-unpack-a24f35a8-20261212-01/cpu-forced-proof.json) ·
[Museum replay](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-unpack-prompt-a24f35a8-20261212-01/museum-proof.json) ·
[CUDA replay](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-unpack-a24f35a8-20261212-01/cuda-proof.json).

### GSQ-RCO codec timing and fused IQ3_S on Windows

On the frozen 480+32 CPU case at `88eb7c31`, the first prefill took
242.27 worker-seconds in IQ3_S dots and 78.69 in IQ2_S. IQ3_XXS took
42.83, IQ2_XS 39.37, IQ4_XS 29.75, IQ2_XXS 29.48, and IQ1_M 8.53.
Worker times can overlap. Expert reads, setup, and routed compute took
14.61, 7.69, and 59.16 seconds of sequenced layer wall time.
[Per-codec counters and replay](D:/Compact_Evidence/candle/runs/qwen4-gsq-codec-profile-88eb7c31-20261212-01/profile-proof.json).

AVX2 fuses IQ3_S sign unpacking and integer lane sums. It keeps the
existing floating-point accumulation and scalar path. The pinned ggml
blocks and dot, 49 real-weight rows, and signed-byte edge cases matched
bit-for-bit. Median packed-row time was 96.07 to 47.92 ms in five pairs.
[Packed-row screen](D:/Compact_Evidence/candle/runs/qwen4-gsq-codec-profile-88eb7c31-20261212-01/screen-retry.log).

Three alternating GSQ-RCO CPU pairs won, with median generation
180.78 to 169.07 s (6.48% less time).
Q4_K_M stayed within the 3% regression bound. The forced 512-position
CPU replay preserved the combined logit and ordered-route digest,
rollback on context refusal, and exact reset. The RTX 4090 repeated
the frozen generation and routes before and after reset with the cache
off. Free VRAM was 22,949 MiB before, 22,057 MiB at the lowest
sample, and 22,949 MiB after release. Peak GSQ-RCO Job memory was
3.00 GiB under the 5 GiB cap.
[CPU timing](D:/Compact_Evidence/candle/runs/qwen4-gsq-iq3-s-fused-88eb7c31-20261212-01/speed-verdict.json) ·
[CPU parity](D:/Compact_Evidence/candle/runs/qwen4-gsq-iq3-s-fused-88eb7c31-20261212-01/cpu-forced-proof.json) ·
[RTX 4090 replay](D:/Compact_Evidence/candle/runs/qwen4-gsq-iq3-s-fused-88eb7c31-20261212-01/cuda-proof.json).

### Routed expert loading at `bc8990f7`

With the cache off, expert reads and setup took 13.94 and 9.39 seconds
of first-pass prefill wall time, and 10.54 and 7.12 seconds after reset.
All routed compute in layers containing any IQ2_S took 8.21 and 8.37
seconds of prefill wall time, including other codecs in mixed layers.
IQ2_S dot workers took 43.35 and 43.82 seconds, which can overlap.
The replay read 84.95 GiB in prefill and 10.93 GiB in decode on each pass.
The profile confirmed fused IQ3_S dispatch and preserved all 32 decision
rows and ordered routes before and after reset.
[Profile](D:/Compact_Evidence/candle/runs/qwen4-gsq-codec-profile-bc8990f7-20261213-01/profile-proof.json).

The loader trial gave admitted imported IQ weights their original packed
allocation, avoiding the borrowed-to-owned copy. The focused tests
matched ggml and checked allocation identity, exact tensor boundaries,
truncation and non-finite scales.
[Reader tests](D:/Compact_Evidence/candle/runs/qwen4-gsq-packed-read-bc8990f7-20261213-01/iq-reader-proof.json).

The candidate also passed the forced 512-position CPU replay, including
pinned ggml at 6 and 30 tokens, the frozen logit and route digest, exact
reset, and context-refusal rollback.
[CPU parity](D:/Compact_Evidence/candle/runs/qwen4-gsq-packed-read-bc8990f7-20261213-01/cpu-forced-proof.json).

Two clean alternating pairs measured 166.34 seconds for the published
loader and 164.57 seconds for the trial, a 1.07% reduction. Even the best
possible third pair could raise the three-pair median gain only to 1.45%.
Concurrent builds excluded other timing legs. The CPU performance gate
kept the trial in scratch and held the 4090 replay.
[Timing verdict](D:/Compact_Evidence/candle/runs/qwen4-gsq-packed-read-bc8990f7-20261213-01/speed-verdict-final.json).

### Expert read stages and two-reader screen

The split trace used the published `bc8990f7` loader on Windows CPU
with the frozen 480+32 case, eight Rayon threads and the expert cache
off. Times below are seconds of sequenced load wall time. Construction
excludes the separately timed IQ validation. Both passes preserved the
frozen decision rows, ordered routes, and exact reset under 5 GiB.

| Pass | Phase | Seeks | Payload | Allocation | IQ validation | Construction | Other load |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Prefill | 0.43 | 14.23 | 1.65 | 0.46 | 6.87 | 0.31 |
| First | Decode | 0.06 | 1.53 | 0.32 | 0.07 | 0.81 | 0.04 |
| Reset | Prefill | 0.42 | 9.66 | 1.48 | 0.45 | 4.78 | 0.32 |
| Reset | Decode | 0.06 | 1.22 | 0.30 | 0.07 | 0.79 | 0.04 |

The 5% target requires about 8.32 seconds from the retained clean
166.34-second generation baseline. The trace left 116.31 seconds
on the first pass and 113.93 after reset outside routed load and
routed compute. Those totals include the rest of the forward path and
capture overhead.
[Split profile](D:/Compact_Evidence/candle/runs/qwen4-gsq-read-breakdown-bc8990f7-20261213-01/load-split-proof.json).

A read-only screen replayed all layers from every fourth frozen chunk.
Two independent file handles shared each layer's admitted spans and
joined before advancing. Exact byte comparisons covered
3,720 spans. Median read-only time was
2.31 seconds serial and 1.47 seconds with two readers.
Applying the observed ratio to the smaller full read window estimates
4.10 seconds saved against the 8.32-second target. This screen
excludes model computation and packed construction.
The estimated saving was too small to advance a runtime candidate.
[Read screen](D:/Compact_Evidence/candle/runs/qwen4-gsq-read-breakdown-bc8990f7-20261213-01/read-screen.json).

### GSQ-RCO CPU forward attribution

One test binary based on the runtime at `17c4df3d` replayed the frozen
480+32 case with eight Rayon threads, five-token chunks and the cache off.
Control, measured first, measured reset and closing control took
167.13, 158.00, 157.11 and 157.24 seconds. All four matched all 32
decision-logit rows and IDs, ordered routes, exact reset, and invalid-token
and context-overflow refusal. Peak Job memory was 2.52 GiB under 5 GiB.
No compiler activity was observed and the Job verified cleanup.

| Exclusive wall seconds | First prefill | First decode | Reset prefill | Reset decode |
| --- | ---: | ---: | ---: | ---: |
| GDN projections | 64.21 | 4.47 | 64.26 | 4.51 |
| Attention | 27.83 | 2.54 | 27.85 | 2.54 |
| Routed load | 17.15 | 2.42 | 16.83 | 2.40 |
| Routed compute | 22.78 | 1.76 | 22.76 | 1.72 |
| Routing and mixers | 6.57 | 1.01 | 6.45 | 0.94 |
| Other measured work | 5.63 | 1.31 | 5.36 | 1.25 |
| Unassigned | 0.295 | 0.031 | 0.219 | 0.029 |

The receipt splits the remaining GDN, embedding, PLE, shared projections,
output head, state, and capture. Exclusive buckets plus residual reconcile
within 1 ns per phase. Control capture cost averaged 9.3 ms in prefill
and 19.8 ms in decode. After subtracting capture, instrumented means
were 4.27 s and 0.36 s below their respective controls. The controls
spread by 9.00 s and 0.89 s, so that signed estimate includes run drift.
[Four-pass receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-forward-attribution-17c4df3d-20261213-01/forward-wall-proof.json).

**Next candidate.** The pinned inventory isolates IQ4_XS in 20 serialized
GDN and attention projections. A standalone AVX2 nibble lookup and packed
dot matched the pinned ggml row and its eight blocks bit-for-bit, and
matched the scalar check on 60 model rows. Both widths won all five
alternating microbenchmark pairs. Applying the smaller median reduction
(70.4%) to the previously measured serialized dot time (31.02 s)
estimates 21.85 s against this run's 8.11 s screening target. Actual model
speedup remains the next gate.
[Packed row screen](D:/Compact_Evidence/candle/runs/qwen4-gsq-forward-attribution-17c4df3d-20261213-01/iq4-screen-proof.json).

### AVX2 IQ4_XS packed dot

Windows x64 selects the packed CPU dot after AVX2 detection. Two
nibble-table lookups recover signed weights. Integer lane sums preserve
the scalar per-block scale, FP32 FMA and final reduction. Hosts without
AVX2 keep the scalar dispatch. The published ggml packed matmul fixture and the
AVX2 lane test cover exact bits, signed activation edges and malformed
inputs.

The two release test trees differ only in `iq4_xs.rs`. Three alternating
cache-off 480+32 pairs, with eight Rayon threads and five-token chunks,
took GSQ-RCO from **167.02 s to 83.62 s**
median (**49.93% lower**, three wins).
Q4_K_M median generation took 61.56 s and
61.96 s. Prefill and median decode timing changes
were 0.42% and
0.83%.
Every leg matched the frozen decision logits and token IDs, retained
ordered routes, refused invalid input and context overflow with unchanged
state, and reset exactly. The final CPU leg for each profile also repeated
generation from the same session after reset. CPU peak Job memory was
3.35 GiB under 5 GiB.
[CPU verdict](D:/Compact_Evidence/candle/runs/qwen4-gsq-iq4-xs-avx2-17c4df3d-20261213-01/cpu-verdict.json).

RTX 4090 hybrid replay matched the CPU results for both profiles through
generation and reset. The existing dispatch checks required shared
projections, compact gate/up upload reuse, the output head and PLE.
Job peak was 3.87 GiB. NVIDIA reported the following free VRAM
readings in MiB.

| Profile | Before | Minimum sampled | After cleanup |
| --- | ---: | ---: | ---: |
| GSQ-RCO | 23,067 | 22,175 | 23,067 |
| Q4_K_M | 23,067 | 22,047 | 23,067 |

[RTX 4090 verdict](D:/Compact_Evidence/candle/runs/qwen4-gsq-iq4-xs-avx2-17c4df3d-20261213-01/cuda-verdict.json).

### GSQ-RCO CPU routed prefill after IQ4_XS

At `a018843d`, the cache-off 480+32 CPU controls took 80.87 and
84.77 s. The first and reset profiles matched all 32 frozen logit rows
and token IDs, ordered routes, reset and refusal. Peak Job memory was
2.52 GiB under 5 GiB. Two overlapped closing controls were excluded.

| Pass | Expert read (s) | Setup (s) | Routed compute (s) | Other wall (s) |
| --- | ---: | ---: | ---: | ---: |
| First prefill | 13.57 | 8.77 | 23.08 | 27.86 |
| First decode | 1.64 | 1.00 | 1.70 | 4.43 |
| Reset prefill | 11.22 | 7.61 | 23.31 | 27.24 |
| Reset decode | 1.48 | 0.99 | 1.68 | 4.24 |

The phase account reconciles in integer nanoseconds. Profile minus
control was -2.93 s in prefill and +0.01 s in decode, including run drift.
[Profile receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-prefill-profile-a018843d-20261213-01/profile-proof.json).

The scratch IQ2_S AVX2 dot matched the pinned ggml row and eight blocks
and passed full-model parity, reset and refusal. Its 76.51 s first pass
saved 6.09 s against the 82.60 s same-binary scalar control median
(7.37%). The 4.13 s screening threshold advanced it to production
qualification.
[Screen receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-prefill-profile-a018843d-20261213-01/screen-proof.json).

### IQ2_S production qualification

Native Windows release tests matched the pinned ggml row and eight blocks,
signed lanes and public mixed-split admission. On frozen cache-off 480+32,
three alternating CPU pairs lowered GSQ-RCO median generation from 81.20 to
76.73 s (5.50%, three wins). Q4_K_M generation, prefill and median decode
changed by +0.45%, +0.29% and +1.28%. Both profiles preserved exact decision
logits, token IDs, ordered routes, refusal rollback and reset.
[CPU proof](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-production-a018843d-20261213-01/cpu-verdict.json).

The RTX 4090 hybrid replay preserved the same results and released its VRAM.
GSQ-RCO took 83.71 s first and 76.84 s after reset, down 3.22% and 4.14%.
Peak Job memory was 3.87 GiB under 5 GiB.
[4090 proof](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-production-a018843d-20261213-01/cuda-verdict.json).

### GSQ-RCO cache and offload screens

A test-only 512 MiB per-layer expert cache lowered median CPU generation
from 73.47 to 65.44 s on counting and from 77.84 to 71.63 s on museum
(10.93% and 7.97%). Both 480+32 cases preserved exact logits, tokens,
routes, reset and refusal rollback. Job peak was 3.11 GiB.
[Cache screen](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-production-a018843d-20261213-01/cache-screen.json).

The largest eligible offload, the Q8_0 residual mixers, accounted for
2.28 s of CPU work against the 3.71 s target before transfer or device
compute. The Q6_K GDN outputs and Q8_0 PLE projections were smaller.
[Offload screen](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-production-a018843d-20261213-01/offload-screen.json).

### GSQ-RCO CPU expert cache

Use `gguf_text::Model::open_gsq_rco_cached` or add both `--gguf-gsq-rco` and
`--gguf-expert-cache` to the pinned CPU GGUF example. The 512 MiB policy
sizes each layer from authenticated packed spans and charges both cache
copies. The default remains uncached, with no sidecar or CUDA admission.

In one Windows CPU release build at `eee5ec7e`, alternating cache-off and
cache-on pairs on frozen 480+32 moved median generation from
76.70 to 70.31 s (8.33% lower) for counting and 80.14 to 78.53 s (2.01% lower) for museum.
Both retained exact decisions, routes, reset and refusal rollback. Packed
reads avoided matched cache hits. Peak Job memory was 2.92 GiB.
[Public cache proof](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-public-cache-eee5ec7e-20261213-01/runtime-verdict.json).

### Routed expert reuse on Windows CPU

The [measurement receipt](D:/Compact_Evidence/candle/runs/qwen4-expert-reuse-064f5dc0-20261211/verification.json)
identifies the local release test build based on `064f5dc0`, including
the working-tree inputs. Test-only instrumentation observed the same
packed reader and routed computation used by generation. Both passes
used eight Rayon threads and a 5 GiB Job. The first pass follows model
authentication, so the Windows file cache may already contain weights.

The 480+32 case spans 96 five-token prefill chunks and 31 single-token
forwards. For each layer and chunk the probe recorded the sorted unique
expert IDs, counted three matrices per expert, and reconciled actual
reader bytes with both generation counters and the frozen totals above.
The 32 decision-row hashes and generated IDs matched each format's CPU
capture. Reset restored empty state, then reproduced the ordered route
and weight digest, selected sets, output and final cache bits.

| Profile | Pass | Phase | I/O | Setup | Routed compute | Wall |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | First | Prefill | 21.147 | 10.631 | 11.056 | 81.515 |
| Q4_K_M | First | Decode | 2.312 | 1.255 | 0.668 | 9.296 |
| Q4_K_M | Reset | Prefill | 21.301 | 9.694 | 13.781 | 84.876 |
| Q4_K_M | Reset | Decode | 2.649 | 1.213 | 1.718 | 12.624 |
| GSQ-RCO | First | Prefill | 20.114 | 10.137 | 91.966 | 190.089 |
| GSQ-RCO | First | Decode | 2.002 | 0.997 | 5.413 | 15.315 |
| GSQ-RCO | Reset | Prefill | 13.439 | 8.298 | 82.304 | 164.609 |
| GSQ-RCO | Reset | Decode | 1.666 | 0.985 | 5.312 | 14.790 |

Times are in seconds. I/O covers seeks and reads. Setup is the rest of
`load_experts`, including allocation, packing and validation. The weights
stay packed. Routed compute includes dot products and ordered reduction.
Wall time also covers attention, shared work, the output head and decision
hashing. Timings exclude authentication and the reset operation itself.

**Simulated 1 GiB payload budget.** Each hit avoids one complete packed
expert load. Prefill requested 78,574 experts on Q4_K_M and 75,070 on
GSQ-RCO. Decode requested 9,920 on each. Hit counts repeated exactly.

| Profile | Policy | Prefill hits | Decode hits | Estimated share of total wall time, first / reset |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | Global LRU | 0.27% | 42.85% | 1.75% / 1.73% |
| Q4_K_M | Per-layer frequency | 49.66% | 31.48% | 18.04% / 16.73% |
| GSQ-RCO | Global LRU | 54.24% | 70.99% | 8.35% / 7.48% |
| GSQ-RCO | Per-layer frequency | 61.41% | 44.97% | 8.85% / 7.86% |

Each simulation starts empty and carries prefill state into decode.
Both look up the whole selected set before inserting misses. Global LRU
uses one byte budget across all layers and touches IDs in ascending order.
The frequency policy divides the budget equally across 40 layers. Each
layer counts one visit per selected ID per chunk. It keeps the most
frequent resident or requested IDs, breaking ties by recency and then
lower ID. Neither policy can fetch unrequested experts. The report also
bins the number of distinct layer-local IDs since each last touch.

**Trial selection.** We selected the Q4_K_M frequency policy, splitting
1 GiB across 40 layers. This fits 15 experts per layer (1,012.5 MiB). Peak
Job memory without the cache was 3.09 GiB. Reserving the full budget
above the larger of the measured peak and memory plan leaves 677 MiB.
A 512 MiB budget covered an estimated 9.54–10.31% of wall time, while
another 256 MiB beyond 1 GiB gained only about two percentage points.
GSQ-RCO peaked at 2.23 GiB and fits 19–36 experts per layer at 1 GiB.
Its longer routed compute limits the benefit. Revisit it after a
measured Q4_K_M gain, especially for decode-heavy prompts.

The estimates charge each hit the mean load time of its layer and chunk.
They omit cache management, pressure on the Windows file cache and changes
in scheduling. This repetitive counting case can favor reuse. The simulation
used uncached inference. See the [measured trial](#q4_k_m-cpu-expert-cache)
for actual cache performance on two prompts.

**Reproduction.** Build the CPU test executable with
`cargo test --release --locked --offline -j 2 -p candle-transformers --lib --no-run`.
Use the bounded Job above with eight Rayon threads, `QWEN4_DEVICE=cpu`,
`QWEN4_PROFILE=q4` or `gsq`, the corresponding `QWEN4_ASSETS` split and
`QWEN4_FROZEN_CAPTURE` pointing to the original `cpu-<profile>-512.log`.
Select the exact ignored test
`models::qwen4::gguf_text::gsq_rco_parity::profile::routed_expert_reuse`
with `--nocapture --test-threads=1`. Save the log and Job terminal at a
fresh common stem with suffixes `.log` and `.job.json`. Run
`python -B tools/qwen4/expert_reuse.py <stem>` to replay the policies.

### Q4_K_M CPU expert cache

Use `gguf_text::Model::open_released_cached` or add `--gguf-expert-cache`
to the CPU example with `--gguf-dir`. Build with
`cargo build --release --locked --offline -j 2 -p candle-examples --example qwen4`.
Use the bounded Job above with `--device cpu`, eight Rayon threads,
`--gguf-context 512 --max-new-tokens 32 --verify-reset` and fresh logit
and Job paths per run. The default remains uncached. This profile uses the
1 GiB policy for the authenticated Q4_K_M CPU split.

Each session keeps up to 15 packed gate, up and down triples per layer
using the frequency policy above. The 1 GiB budget includes the 1,012.5 MiB
payload and a bookkeeping allowance. The 5,196,687,376-byte admission plan
reserves a second 1 GiB for worst-case replacement during a forward.
Unchanged entries share immutable weights. The cache commits with the
decoder only after the head succeeds. Reset clears entries, ranks and
counters. `Session::expert_cache_stats` and `gguf_profile.expert_cache`
report successful requests since reset. Resident bytes count packed payload.

The [CPU comparison](D:/Compact_Evidence/candle/runs/qwen4-expert-cache-064f5dc0-20261211/verification.json)
used one local release binary based on `064f5dc0`. The [frozen prompts](D:/Compact_Evidence/candle/runs/qwen4-expert-cache-064f5dc0-20261211/prompts.json)
each contain 480 input IDs. Counting has 38 distinct IDs and the museum
exhibit brief has 296. We ran counting off then on, and museum on then
off, with one reset replay per Job. Each pair matched all 32 full F32
decision rows, generated IDs, text and budget stop exactly. Counting also
matched the original CPU capture. Prefill and 31 decode forwards are in
seconds, first pass / replay, excluding authentication and reset.

| Prompt | Cache | Prefill (s) | Decode (s) | Total (s) | Peak Job (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Counting | off | 62.740 / 59.459 | 8.437 / 8.483 | 71.177 / 67.942 | 3.12 |
| Counting | on | 52.861 / 55.303 | 7.732 / 7.959 | 60.593 / 63.262 | 4.41 |
| Museum | off | 74.958 / 74.956 | 9.157 / 9.093 | 84.115 / 84.049 | 3.12 |
| Museum | on | 68.247 / 75.529 | 8.158 / 8.420 | 76.405 / 83.949 | 4.41 |

| Prompt | Prefill hits / requests | Decode hits / requests | Evictions | Packed bytes avoided per pass |
| --- | ---: | ---: | ---: | ---: |
| Counting | 39,022 / 78,574 | 3,123 / 9,920 | 2,494 | 74,574,397,440 |
| Museum | 30,676 / 94,499 | 3,582 / 9,920 | 3,920 | 60,618,571,776 |

Keep the cache opt-in. Logical reads fell by 47.6% on counting and
32.8% on the museum brief. Counting generation took 14.9% less time on
the first pass and 6.9% less on replay. Museum generation took 9.2%
less on the first pass. Replay prefill took 573 ms longer and decode
saved 673 ms. Clearing the cache raised reset time from 2 to 107 ms,
leaving the reset-plus-generation totals effectively tied at 84.051 s
off and 84.056 s on. Counting reset took 3 ms off and 79 ms on.
One pair per prompt on a shared host gives limited timing evidence.
This comparison supports keeping the Q4_K_M cache opt-in.

The forced CPU test with `QWEN4_EXPERT_CACHE=1` and `QWEN4_PROFILE=q4`
matched pinned ggml at 6 and 30 tokens, then matched the frozen 512-position
digest over logits and ordered router IDs and weights. It checked three
matrix reads per miss, a failed final forward, position-513 refusal and
exact reset. This separate Job peaked at 4.54 GiB.

## Neighboring CPU checks

The 33-shard BF16 CPU run selected `25, 271, 6065, 3296, 198, 198` on
both 5+1 and 3+2+1. Absolute logit error versus the pinned publisher
peaked at 0.25 and 0.375, respectively. Layer-0 witnesses matched and
each schedule reproduced its cache and logits exactly after reset.
The Unicode prompt reproduced the archived rows separately for BF16,
persisted Q8 layer 39 and persisted Q8 layers 38+39. The two packed
configurations made 7 and 14 shared-down calls.

Layer-39 PTQ1_0 expert 90 dispatched on the natural hit and preserved
all unaffected rows. Expert 103 reproduced its own swallows, trout
and mend-koi decisions and route counts. The respective first-pass
prefill/decode call counts were 4/6, 3/5 and 3/0. These checks preserve
the original evaluation decisions. The calibration prompt and the
long generation cutoff provide no evidence of general answer quality.

## Regression contract

Run the ignored `hybrid_ple_golden`, `hybrid_packed_projections_and_conv`
and `hybrid_shared_gate_up_reuses_compact_upload` tests in the CUDA release
test binary. Run the ignored `bounded_profile` test
for each combination of `QWEN4_PROFILE` (`q4` or `gsq`) and `QWEN4_DEVICE`
(`cpu` or `cuda`). Supply `QWEN4_ASSETS`, `QWEN4_REFERENCE` and
`QWEN4_LONG_IDS`. The last is a JSON array of 512 IDs made by repeating
the common 30-token ggml decision input and taking the first 512.
Use `qwen4-gguf-integrate-20261205` or `qwen4-gsq-rco-cpu-20261207`
under `$evidence` for the respective reference directories.
[Long IDs](D:/Compact_Evidence/candle/runs/qwen4-hybrid-20261211/long.json)
and [generation inputs](D:/Compact_Evidence/candle/runs/qwen4-hybrid-20261211/cases.json)
are preserved separately.
Compare the combined full-vocabulary and ordered route SHA-256 within
each format. The short cases compare directly to retained ggml.
The forced run processes 480 positions in chunks of five and the last 32
singly. Position 513 must fail before a read and preserve the cache.

For paired generation evidence, retain each log, F32 rows and Job report
under a common stem with extensions `.log`, `.f32` and `.job.json`.
Use the CPU and CUDA release executables named `cpu.exe` and `cuda.exe`
in the evidence directory. The 512 case requires 480 prompt IDs and 32
natural generation steps. Its last selected token is returned without
another forward, so the final position count is 511.

The paired verifier requires nonnegative integer millisecond timings
for first prefill, reset, replay prefill and every cached forward in each
pass. Count a terminal EOS decision when checking the number of steps.
Keep the CPU expert cache off in paired runs. Packed expert bytes must
agree by stage, with zero decode bytes only for a single decision. In a
separate cached Q4_K_M CPU capture, zero decode reads can also mean
every decode request hit. Check hits, misses and resident bytes together.

Use `--require-output-projection` for fresh pairs. Each side must report
calls, rows and F32 input and output bytes per pass. Count one head call
and one row per decision including EOS. The native reset check compares
both passes. The verifier counts PLE and shared work by decoder chunk.
For a new shared gate/up capture, also pass `--require-shared-gate-up`.
It requires the upload counter in both device phases and checks the exact
payload reduction. Omit it when replaying captures with separate uploads.
To replay captures that predate the output projection counters, omit
`--require-output-projection`.
A one-sided report always fails. The verifier checks agreement within a
pair. For a frozen regression, also compare the prompt IDs and per-format
logit digest with the retained CPU reference.

```powershell
python -B tools/qwen4/verify_hybrid.py --require-output-projection --require-shared-gate-up --cpu $cpuStem --cuda $cudaStem --profile q4 --context 512 --budget 32 --vocab $vocab --config "$inputs/checkpoint/tokenizer_config.json"
```

---
AI-edited: 2026-12-11 | agent=Codex/root | task=qwen4-hybrid | change=document backend selection and exact paired replay
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=distinguish original measurements from the publication replay
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=separate measured expert reads from potential transfer savings and specify replay evidence
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=record frozen routed expert reuse and bounded CPU cache estimates
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=document CPU cache admission and measured Q4_K_M comparisons
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=record decision-only CPU output counts and both GGUF replays
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=document projection replay and distinguish paired reads from CPU cache checks
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=separate decision-only transfer targets from the qualified full-head baseline
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=bind scoped CPU replay separately from local optimization measurements
AI-edited: 2026-12-12 | agent=Codex/root | task=work | change=record RTX 4090 decision-only projection proof
AI-edited: 2026-12-12 | agent=Codex/root | task=work | change=record paired Qwen4 Windows timings
AI-edited: 2026-12-12 | agent=Codex/root | task=work | change=close GSQ-RCO paired timing
AI-edited: 2026-12-12 | agent=Codex/root | task=qwen4-optimization | change=record placement and scheduling proof and queue packed IQ profiling
AI-edited: 2026-12-12 | agent=Codex/root | task=qwen4-optimization | change=record qualified IQ3_S quartet unpacking
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record fused IQ3_S qualification
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record GSQ-RCO packed expert loading measurements
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record GSQ-RCO expert read attribution and screen
AI-edited: 2026-12-13 | agent=ChatGPT/root | task=review-recheck-cleanup | change=include shared-upload test and strict flag in current regression commands
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record GSQ-RCO forward attribution and IQ4_XS screen
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record IQ4_XS CPU performance and 4090 parity
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record post-IQ4 routed prefill attribution and the IQ2_S screen
AI-edited: 2026-12-13 | agent=Codex/root | task=cleanup | change=trim retired timing guidance and clarify the IQ2_S screen
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record IQ2_S qualification and measured GSQ-RCO follow-ups
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=record the qualified public GSQ-RCO CPU cache and 5 GiB gate
AI-edited: 2026-12-14 | agent=Codex/root | task=work | change=distinguish the separate resident expert placement
