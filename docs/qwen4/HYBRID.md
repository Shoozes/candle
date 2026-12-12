# Qwen4 GGUF text on Windows CPU and hybrid CUDA

Use the authenticated Q4_K_M three-part directory or the GSQ-RCO directory
containing the text file and its BF16 n-gram table. The [source pins](SOURCES.md)
and [CPU profile](CPU_ADMISSION.md) identify the assets. CPU is the default.
The CUDA build accepts either base GGUF. BF16, persisted shared-down Q8
and routed PTQ1_0 sidecars remain CPU profiles.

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

## Optimization priorities

1. Profile selected expert reads before increasing the offload. For
   480+32 the CPU requested 156,587,655,168 packed bytes on Q4_K_M
   and 102,945,030,144 on GSQ-RCO. These are logical reads and can hit
   the Windows file cache. Measure expert reuse before allocating a cache.
2. Avoid downloading prefill logits for positions the caller discards.
   Keep the full-row mode for trace comparison and retain exact decision
   rows for generation. Fuse gate/up uploads and retain immutable PLE
   constants and taps on the device if transfer traces justify it.
3. Keep the routed IQ expert work parallel and reduce in the original
   router order. At eight Rayon threads, first CPU prefill for the same
   26-token GSQ-RCO prompt took 32.175 s on the original binary and
   11.521 s after the change. Warm replay took 31.096 s and 10.293 s.
   All decision logits matched. This single comparison does not establish
   a general speedup. The hybrid runs show no consistent decode advantage.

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

Run the ignored `hybrid_ple_golden` and `hybrid_packed_projections_and_conv`
tests in the CUDA release test binary. Run the ignored `bounded_profile` test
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

```powershell
python -B tools/qwen4/verify_hybrid.py --cpu $cpuStem --cuda $cudaStem --profile q4 --context 512 --budget 32 --vocab $vocab --config "$inputs/checkpoint/tokenizer_config.json"
```

---
AI-edited: 2026-12-11 | agent=Codex/root | task=qwen4-hybrid | change=document backend selection and exact paired replay
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=distinguish original measurements from the publication replay
