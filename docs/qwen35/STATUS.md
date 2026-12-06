# Qwen3.5 Compatibility Status

## Scope and current state

### Qwen4 Windows CPU text

[Qwen4-35B-A3B](../qwen4/STATUS.md) is selected under this overlay with its own
model namespace and source pins. Tiny Windows CPU fixtures cover PLE hashing,
bounded BF16 row reads, the PLE layer, gated residual, routed/shared MoE,
Gated DeltaNet and selected attention. The four-layer synthetic text graph
passed FP32 and BF16 parity, and native Rust encoding matched the ten
released-tokenizer cases. The bounded released BF16 prompt path and one
persisted packed Q8_0 projection have separate CPU proof. The full
Q4_K_M GGUF CPU text path was published at `501c574c`.
[Qwen4 proof and remaining scope](../qwen4/STATUS.md#current-boundary).

### Bonsai 2 2B PTQ1_0 CUDA

The pinned Bonsai 2 checkpoint passed the Windows CPU comparison before the
RTX 4090 run. The existing `HybridGpuModel` keeps its Hadamard transforms and
recurrent and attention state on the host. PTQ1_0 token-row lookup and packed
dot products run on CUDA. This profile uses the version 2 tied head.
[Pinned artifact and CPU proof](../fork-compat/BONSAI_CPU.md#bonsai-2-2b-ptq1_0-windows-cpu-qualification).

On the RTX 4090, all 248,320 logits matched the retained CPU row bit-for-bit
at the four-token prefill and at both fixed cached decode steps. The reset
replay reproduced all three rows exactly under the same 32-position ceiling.
All 151 live PTQ1_0 buffers matched their original GGUF payloads after replay
and totaled 411,271,168 bytes (392.2 MiB). The output head shared its packed
allocation with the embedding. Free VRAM decreased by 416 MiB at load and
returned to the measured pre-load value after the model was dropped.

The model-free CUDA check covered row lookup, invalid indices, and batched
matmul with both activation rounding modes. The qualified profile is text
on the pinned checkpoint. Vision remains held.
[Native CUDA qualification receipt](D:/Compact_Evidence/candle/runs/bonsai2-2b-cuda-20261129/summary.json).

The follow-up device check rejects CPU weights with CUDA input and rejects
weights and input from different CUDA contexts before kernel dispatch. The
RTX 4090 component check passed those cases alongside valid packed lookup
and matmul. The production receipt above remains bound to its original
runtime source.
[Device admission recheck](D:/Compact_Evidence/candle/runs/bonsai2-review-cleanup-20261129/summary.json).

One Windows release executable passed the scoped CPU and RTX 4090
model replays and the CUDA component regression. Its fresh CPU logit
file matched the retained CPU bytes. CUDA matched every logit and the reset
and packed VRAM readback checks passed.
[Supplier candidate and proof](D:/Compact_Evidence/candle/runs/bonsai2-supplier-candidate-20261129/summary.json).

### Qwen3.8-27B Windows production qualification (2026-11-29)

Published runtime `e1a3cf34` passed both production CPU gates before the
hybrid RTX 4090 gates. The pinned Q4_K_M backbone and BF16 projector passed
text and single-image parity against llama.cpp at a 128-token context.
Vision uses the AVX-512 BF16 host encoder in both profiles.
[Exact results and evidence](VISION.md#published-runtime-qualification).

The [prompt and one-image example](../../candle-examples/examples/qwen38/README.md)
passed the pinned llama.cpp CPU comparison and matched the CPU result on the
hybrid RTX 4090. The opt-in [practical profile](VISION.md#practical-context-and-image-profile)
also passed on both backends at 512 positions and 256 image rows, with 32
generated tokens at the position ceiling.

### Earlier Qwen3.8-27B text qualification (2026-11-29)

The dense text loader now admits Q4_K and Q6_K matrices with a whole number
of quantization blocks per row. Existing F32-only roles and the MTP rejection
still apply. The five native admission tests passed. A separate header-only
probe accepted all 851 tensors across 64 decoder blocks in the pinned
[Qwen3.8-27B Q4_K_M text candidate](https://huggingface.co/qtum/Qwen3.8-27B-GGUF/blob/43b96c5f2827ac714f5ef9deb8f26d7cca7b283d/Qwen3.8-27B-Q4_K_M.gguf).
The complete 17,743,780,512-byte GGUF is retained in `D:\Models` and matches
SHA-256 `770b1b9c876ef68c8feb267156598fe185a6fb413d132eb2c459715dd99dc63c`.
Moving the SHA-256 buffer off the stack also allowed the complete artifact
to open in a native Windows executable with its default main-thread stack.
The release CPU harness compares two prompts of 16 and 31 tokens against
llama.cpp b11765 (`9df0b73c7`) with a 128-token context and single-token
microbatches. The public CPU path streams the K-quant weights with
`GenericRowwise` projections. CPU passed before the RTX 4090 replay on the
same final candidate. Both backends matched all six greedy tokens and both
exact reset replays. Both recorded the same six raw log-probability errors,
with a maximum of 0.000996759 against the 0.05 limit. Their bounded native Jobs
exited zero and the owned processes were absent after cleanup. CUDA used
18,093 MiB of total device memory at its sampled peak, up from 882 MiB before
the run. The release binary also passed 15 focused model-free tests covering
Qwen and the two neighboring CUDA K-quant dispatches. The locked/offline CPU
library check passed for `candle-core`, `candle-nn`, `candle-transformers`,
and `candle-vlm`.

The scoped x86 Q6_K correction groups the zero-point correction in the same
accumulation lanes as the reference and uses nearest-even Q8_K activation
rounding. On a matched first-token layer-zero QKV input, all 10,240 output
values were bit-identical. F32 recurrent alpha/beta projections use the
existing GGML-order dot product on the host. The two F32 coefficient matrices
were the first mismatch on bit-identical inputs. That change made all 64
first-token decoder block outputs bit-identical and eliminated the subsequent
Q8_K half-step crossing. The hybrid CUDA path reuses the dense Q6_K Q8_K
activation kernel and selects a separate single-row Q4_K fold with the CPU
accumulation order. All 61,440 sampled projection values matched the CPU
bit-for-bit. State and F32 coefficient computation remain on the host. This
qualification covers the pinned text GGUF, native Windows x64 and the two
token-ID prompts in a 128-token context.

[CPU parity evidence](D:/Compact_Evidence/candle/runs/qwen38-27b-text-preflight-20261127/cpu-parity-result.json) ·
[CUDA parity evidence](D:/Compact_Evidence/candle/runs/qwen38-27b-text-preflight-20261127/cuda-parity-result.json).

### Qualified 4B path

Source closeout (2026-10-12): the owner authorized guarded publication of
recovery, opt-in grouped projections and the reviewed failure diagnostics.
The exact source/tree and final native gate are identified by Candle's
`artifacts/publication/last-push.json` when it matches HEAD. Component evidence
below remains source-bound; no new retained-model qualification or consumer
activation follows from publication.

October 12 review cleanup at unchanged main `4c2dfaf3`: the observer path now
retains readable completed projection results when a later projection fails,
including Sequential FFN-gate and recurrent-QKV observations. Grouped reads
the available prefix once, returns the original error and re-runs no kernels.
CPU regression tests pass nine/four ignores; bounded CUDA twelve/ten ignores,
with exact recovery, successful observer order and failure-prefix controls.
Frozen authored replay remains exact and faster in 97/100 recurrent and
93/100 FFN pairs. The [performance guide](PERFORMANCE.md) lists current medians. Original model
receipts are unchanged and no new production qualification is claimed.
The repaired source also passes the complete native Candle gate, including
strict CPU Clippy and the maintained library/example matrix. Strict affected
CUDA Clippy also passes; both bounded CUDA owners exited and released.

Maintained-model forward batch (2026-10-12), starting at Candle `4c2dfaf3`:
CPU and hybrid prefill/decode now validate tokens/context before mutation,
preserve caches on admission rejection, and reset all caches/position on
execution failure. CPU `prefill_with_cancel` shares the hybrid token-boundary
contract. No cache snapshots are copied. Authored two-block CPU tests pass
eight/four ignores; bounded CUDA tests pass ten/ten ignores, including exact
recovery, component logits and observer ordering in both projection modes.

`HybridGpuModel::load_with_projection_mode(..., device, mode)` adds explicit
`HybridProjectionMode::{Sequential, Grouped}`; ordinary `load` stays
Sequential. Grouped uploads recurrent QKV/Z/alpha/beta or FFN gate/up input
once, executes the same scoped kernels, concatenates outputs on-device and
downloads once. It preserves F32/Q8 mixtures and reduction order. Matched
authored measurements improve medians 37.4% recurrent/15.1% FFN; exact
outputs pass every pair. This is component evidence, not retained-model
latency/qualification. Production inference needs its own fresh allowance.
Active implementation files are `cpu.rs`, its two test modules and these
records. The next production task is a clean source/binary-bound qualification
proposal; no Edge activation, consumer edit, commit or publication occurred.

Pre-overlay Candle baseline: `main` at
`0c0bc3ecb7eed3eb22c8fa08a190741c84f2bb56`. Active files are `candle-transformers/src/models/qwen35/`,
the scoped Q8_0 CPU/CUDA core and CUDA kernel paths, model registry, fixture,
bounded runners, and overlay records. Bounded Q8_0/F32 admission, the native
CPU reference gate, and the exact-artifact GPU-resident-projection/host-state
hybrid gate pass. No Edge product activation or 27B/IQ/MTP support is claimed.

The pinned Edge checkout is
`C:\Users\jc816\OneDrive\Desktop\Gen-App\EdgeSymbio` at
`37d475efa873841cd31751a29b3e29d7804197fa`. Its retained proof root is
`runtime-data/proofs/candle-qwen35-20260930`. The local GGUF was verified at
4,482,403,200 bytes and SHA-256
`fd6dcc1ea357b483ae2517b482bf328181e5b371b65661c734aa133407ae2572`
before the user's storage cleanup. It was subsequently deleted from
`C:\llamacpp\models\Codename-B-8B-Instruct.Q4.gguf`. With explicit owner
approval, the exact public replacement was downloaded from
`mradermacher/Darkidol-Ballad-4B-GGUF` revision
`0fc1207385c1655f27e2bb93c72115ee8ac12369` to
`D:\CodexStorage\models\qwen35\Darkidol-Ballad-4B.Q8_0.gguf`. The complete
download measured 4,482,403,200 bytes and the same SHA-256. Its published LFS
identity matches; this does not establish the deleted file's original download
history. `Artifact::open` rehashes the whole file before each model test.

The five retained Edge proof hashes matched the handoff on this PC:

| File | SHA-256 |
| --- | --- |
| `codename-b.inspection.json` | `a9de899468afd3b407c3091680cf80a0403902f5e3388a435350330db9343d1c` |
| `qwen3-8-27b.inspection.json` | `16fed57be7297aa1b2b671d6761bea39ec7779e4f1630def96cdabb140091d1e` |
| `reference.json` | `248ab522e2ef472ff436db5fed65256125f8cd0d390bf7a7130e60cf8117572c` |
| `reference-job.json` | `a759f8aad29bb45fa9a47e988aea2b085af04355744b058c1716de30ceedc9b5` |
| `capture_reference.py` | `5a21f64ab1942c74c86936b65562b4e476dfb1b5fe4b0cdf0e7c8a3106e00b57` |

The copied Candle fixture has SHA-256
`0c5315e7289e719a9500c94a0faaa4ef7d42c8a4429d1a702ca88429ead121a9`,
matching the pinned Edge checkout byte-for-byte.

## Proven behavior and latest verification

- Admission rejects wrong architecture, missing/extra tensors, invalid
  ranges, shapes, dtypes, and resource budgets. The hash-pinned external
  inventory has 426 tensors: 249 Q8_0 and 177 F32.
- The CPU path uses token-sequential prefill, converted V-head ordering with
  tiled Q/K repetition, recurrent convolution FIFO and matrix state,
  full-attention KV state, and position reset. Its Q8_0 matmul call is scoped
  to GGML-compatible 32-value activation arithmetic; other Candle callers
  retain their existing path.
- A pinned llama.cpp `ubatch=1` 8-token layer capture and a bounded Candle
  token-7 capture match bit for bit through all 32 layer outputs after the
  GGML F32 attention score, softmax, and value-dot arithmetic changes. This is
  a diagnostic component result for that token, not broader full-vector
  qualification. Evidence is under ignored `artifacts/qwen35/` with label
  `layers-scoped-token-7-kqv-layer19` and reference label
  `ubatch-1-tokens-8-attn27`.
- The strict exact-artifact fixture run passed on native Windows CPU:
  49-token prefill, cached decode `[19, 248046]`, EOS, identical top-10 token
  sets at both positions, and maximum absolute raw-logprob error
  `0.00005283917236376112` across 20 compared token IDs (limit `0.01`).
  After unrelated `[10,20,30]` input, reset exactly replayed the first
  Candle raw-logit vector. The runner completed in `335.94` seconds with
  `4,548,972,544` sampled peak private bytes and `40,570,953,728` bytes
  free on C:. Its deadline was 480 seconds, with sampled memory and disk
  floors; those checks are not a hard memory cap. Evidence:
  `artifacts/qwen35/parity-parity-scoped-attention-arithmetic-{job.json,stdout.log,stderr.log}`.
  That saved report's legacy `cpu_path=vnni` names the default process mode;
  its `model_q8_matmul=scoped_ggml_q8_0` records the actual model path. The
  runner now reports `cpu_mode=process_default` to avoid that ambiguity.
- `cargo test --locked --offline -p candle-transformers qwen35 --lib` passed:
  5 tests, 3 external-model tests ignored. The exact header inventory passed
  separately after 85.96 seconds; the strict fixture passed under the bounded
  runner. `cargo test --locked --offline -p candle-core --lib` passed 27/27;
  `cargo test --locked --offline -p candle-transformers --lib` passed 134/134
  with 4 external-model tests ignored.
- `cargo fmt --all -- --check`, locked offline `cargo check` for `candle-core`,
  `candle-nn`, `candle-transformers`, `candle-vlm`, and the
  `quantized-lfm2` example passed. The summary-bank verifier, LFM2-VL
  mod-manifest verifier at its declared upstream baseline, and repository
  fork-overlay verifier at the task's rolling baseline passed. `git diff
  --check` passed. The complete local source and document diff was inspected.
  An initial LFM2-VL manifest invocation with the task's rolling baseline
  failed its fixed 17/146 upstream-delta count; using that verifier's declared
  upstream baseline passed 17/146. This was a baseline argument error, not a
  source or test failure.

## Release CPU performance and CUDA assessment

The bounded native release benchmark is documented in `PERFORMANCE.md` with
exact commands, warm-up, sample inputs, artifact hash, thread settings,
loading phases, throughput variation, sampled memory, and report paths. The
unprofiled 16-token prefill and 16-token cached-decode control averaged 9.52
and 9.45 tokens/s over three repeats. All 23,904 measured projection calls
over those repeats used Q8_0 weights and accounted for about 7.417 of 10.09
inference seconds in the profile. The benchmark's fixed decode IDs and short
prompt are for throughput measurement; the pinned acceptance fixture remains
unchanged. The static Q8_0 scheduling and recurrent scratch reuse candidates
were reverted after matched runs did not establish a safe throughput gain.
Unrelated game work on the PC was not measured during those runs, so the
timing differences are not an isolated code-effect estimate.

The final reverted-source release test build passed in the bounded D: target.
Its strict post-benchmark parity replay passed in 18.48 seconds: 49-token
prefill, cached decode `[19, 248046]`, EOS, identical top-10 sets, maximum
absolute raw-logprob error `0.0000528391723637611` across 20 IDs, and exact
reset replay after unrelated input. Sampled peak private memory was
4,545,609,728 bytes. Evidence is
`artifacts/qwen35/parity-parity-release-final-performance-{job.json,stdout.log,stderr.log}`.
The release binary's targeted Qwen3.5 tests passed 5/5 with four external
tests ignored. The serial locked offline native check passed for `candle-core`,
`candle-nn`, `candle-transformers`, `candle-vlm`, and the `quantized-lfm2`
example in the D: target. Its first attempt was interrupted by an execution
transport disconnect after compiling dependencies and had no usable
completion result; the resumed command completed successfully in 1m 36s.
The summary-bank verifier, LFM2-VL manifest verifier at its declared upstream
baseline, and fork-overlay verifier at the rolling baseline passed after the
performance document and route changes. `cargo fmt --all -- --check` and
`git diff --check` passed. The RTX 4090 feasibility assessment found
generic Q8_0 CUDA kernels but no Qwen3.5 device-resident forward path; no CUDA
build or execution was attempted. Cancellation is not exposed by this
synchronous CPU model, and the short repeated benchmark only establishes a
sampled peak memory, not a long-run leak bound.

## 2026-10-01 CUDA correctness checkpoint

- The Windows CUDA 13.3/MSVC release build passed in the bounded D: target.
  `HybridGpuModel` is gated by the `cuda` feature and a CUDA device. It keeps
  Q8_0 projection weights on device and scalar/recurrent/attention state on
  host. The generic CUDA Q8_1 arithmetic failed the unchanged full fixture;
  its first recurrent QKV mismatch was traced to two activation bytes and
  reduction order. The scoped Q8_0 CUDA kernel now reproduces the pinned
  AVX2/FMA CPU order. The first token's 32 layer outputs were bit identical.
- The final exact 4B CUDA fixture passed 49-token prefill, cached decode
  `[19, 248046]`, EOS, identical top-10 sets, and maximum absolute raw-logprob
  error `0.00005269050598144531` across the reference comparisons (limit
  `0.01`). Reset and post-cancellation replay matched the first CUDA logits
  exactly. Cancellation was observed at prefill check eight. CUDA free memory
  remained `19,646,119,936` bytes at the sampled loaded/replay points; the
  bounded job recorded `5,407,723,520` peak private bytes over 19.40 s.
  The final fail-closed source replay passed the same gate in 19.87 s with
  `5,407,240,192` sampled peak private bytes. Evidence: ignored
  `artifacts/qwen35/cuda-{recovery,failclosed}-parity-1.*`.
- The final projection test matched all 9,216 CPU outputs bit for bit, and
  rejected the unsupported two-row scoped call and forced dequantization in
  the scoped call. The generic forced fallback remains a diagnostic path.
  Evidence: `artifacts/qwen35/cuda-failclosed-projection-1.*`. The native CPU
  strict fixture passed separately in 16.60 s under
  `artifacts/qwen35/cuda-final-cpu-parity-1.*`.
- The CUDA build's synthetic Qwen tests passed 5/5 (seven external tests
  ignored), and the shared-FFI GPT-OSS focused tests passed 46/46 (one owner
  artifact test ignored) after the final fail-closed source edit.
  Locked/offline CPU checks passed for `candle-core`,
  `candle-nn`, `candle-transformers`, `candle-vlm`, and the `quantized-lfm2`
  example; locked/offline CUDA checks passed for `candle-core` and
  `candle-transformers`, with the final CUDA-only edit checked again under
  `artifacts/qwen35/cuda-failclosed-cuda-check-1.json`.
  `cargo fmt --all -- --check`, `git diff --check`,
  and `scripts/verify-fork-overlays.sh --rolling-baseline
  0c0bc3ecb7eed3eb22c8fa08a190741c84f2bb56` passed. WSL Bash was
  denied by the host, so the overlay verifier used the installed Git Bash
  with process-local `/usr/bin:/mingw64/bin` PATH. No publication occurred.

## 2026-10-01 sealed context latency checkpoint

The separate Edge owner completed a distinct short-lab Qwen4B CPU/CUDA
consumer path and a symbio-code diagnostic receipt pass. Its initial native
1,024-token context replay passed tokens/logits but took 176.392 s generation,
above the 90 s Responses deadline. The normal provider remains disabled.
Those application results are owner handback evidence, not checks executed in
this Candle task; see `INTEGRATION.md` for the exact handoff boundary.

On the same hash-pinned GGUF and sealed Edge token IDs, the new Candle release
profile first measured 115.846 s prefill. The measured host attention and
recurrent state loops, intermediate vocabulary projection work, and the
scoped Q8_0 CUDA kernel were optimized in small cuts while retaining the
original 64-lane FMA reduction order. The final scoped projection proof is
bit exact across all 9,216 values. Three final-source context runs measured
50.751, 50.630, and 50.621 s prefill plus 68-72 ms cached decode. All matched
the Edge selected IDs `[19, 248046]`, top-10 token sets, and a maximum checked
raw-logprob error of 0.0002502 (limit 0.01). One additional full reset replay
and post-token-512 cancellation replay were exact. CUDA free memory stayed at
19,646,119,936 bytes across sampled context sessions. Exact commands,
conditions, per-stage evidence, and caveats are in `PERFORMANCE.md`.

The final-source strict 49-token GPU trace, reset, and cancellation gate
passed under `artifacts/qwen35/cuda-eight-lane-short-1.*`; the native CPU
strict trace passed under `cuda-context-optimized-cpu-proof-1.*`. Qwen unit
tests passed 7/7 (four external tests ignored); shared GPT-OSS CUDA regression
passed 46/46 (one owner-artifact test ignored). Locked/offline native CPU
checks passed for core, nn, transformers, VLM, and the `quantized-lfm2`
example; CUDA checks passed for core and transformers.
`cargo fmt --all -- --check`, `git diff --check`, and the fork-overlay verifier at rolling
baseline `0c0bc3ecb7eed3eb22c8fa08a190741c84f2bb56` passed. The shared
GPT-OSS regression and those checks were executed on final source; only
documentation was updated afterward. No commit or publication occurred.

## 2026-10-01 source closeout

The complete native locked/offline repository gate passed after a bounded
strict-Clippy repair: private observer aliases and equivalent iterator
spelling preserve arithmetic and order. The transformer suite passed 138
tests with five external-model tests ignored; all maintained library/example
checks, strict Clippy, formatting, summary/layout/overlay verifiers, and
whitespace passed. The log is retained outside Git as
`%TEMP%/codex-candle-closeout-20261001-gate-final.log`.

This gate is source/unit-test evidence. The retained exact-artifact CPU/CUDA
and context receipts above keep their original tested source identities;
no production model, CUDA, or application qualification was rerun here.
Separate local overlay checkpoints are prepared for review. Publication is
blocked on a supported secure authentication route for the owned helper.

## Known limits and exact next task

This pass qualifies only the exact Q8_0/F32 4B artifact, strict 49-token
reference and one sealed 1,024-token context input. The first-token layer
outputs and one Q8_0 projection have full-vector GPU/CPU equality; broader
component vectors, other contexts, fully device-resident recurrent/attention
execution, and long-running memory remain unqualified. Cancellation is at
token boundaries. EdgeSymbio/symbio-code have a distinct short-lab integration
and diagnostic pass, but normal provider activation, tool/coding/output
capacity, and an end-to-end 90-second application gate on this optimized
Candle source remain unqualified. The exact next milestone is an Edge owner
rebuild and sealed 1,024-token Responses rerun under the existing 90-second
deadline with resource/receipt checks, followed by symbio-code consumer
qualification. The owner authorized this closeout and publication round; the qualified
source checkpoint remains local until its secure publication route is available.

---
AI-edited: 2026-10-12 | agent=Codex/root | model=unknown | effort=unknown | task=maintained-models-publish | change=closed out verified scoped progress while retaining numerical qualification gates
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-2b-cuda | change=record pinned CPU parity and packed VRAM proof
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-review-cleanup | change=bind the device admission regression to its own proof
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-supplier-candidate | change=record the exact clean-source proof and route guarded delivery
