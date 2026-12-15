# Qwen4 GSQ-RCO long-context CPU inference

This Windows profile uses the [pinned GSQ-RCO pair](CPU_ADMISSION.md) and the
published tokenizer. Use the original checkout and the pinned MSVC environment
in [CPU replay](GGUF_CPU_REPLAY.md). All inference, document processing and
source selection run locally. The [hybrid 512-position profile](HYBRID.md)
has separate evidence. The [128K hybrid run](RESIDENT_CUDA.md#native-128k-on-the-rtx-4090)
and [F16 CUDA checks](RESIDENT_CUDA.md#choosing-kv-precision) use a
separate Windows Job that includes device allocations.
The longest full CPU result below is 64K.

## Running the CPU example

The flags below select the CPU profile and its optional 512 MiB expert cache.
Supply a fresh Job report path for every invocation. The model's admission
estimate covers tensor payloads and working buffers. The Windows Job enforces
the process limit independently.

```powershell
cargo build --release --locked --offline -j 2 -p candle-examples --example qwen4
if ($LASTEXITCODE) { throw 'Qwen4 build failed' }
$evidence = 'D:/Compact_Evidence/candle/runs'
$runner = "$evidence/qwen38-27b-text-preflight-20261127/artifacts/windows_job_runner.py"
$inputs = "$evidence/qwen4-ple-bootstrap-20261204/delivery/inputs"
$vocab = "$evidence/qwen4-cpu-tokenizer-20261204/tiktoken.model"
$split = 'D:/Models/Qwen4-35B-A3B/gguf/0742705378427bf2655f4cfbbfa4cc1a03d37a97/GSQ-RCO'
$run = "$evidence/qwen4-gsq-long-eee5ec7e-20261213-01"
$question = (Get-Content -LiteralPath "$run/full32.key.json" -Raw | ConvertFrom-Json).question
$report = Join-Path $run ("check-" + [guid]::NewGuid() + ".json")
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:RAYON_NUM_THREADS = '8'
$env:HF_HUB_OFFLINE = '1'
$job = @('--bounded', '--timeout-seconds', '26000', '--job-memory-bytes', '8589934592',
         '--minimum-available-memory-bytes', '10737418240', '--active-process-limit', '8',
         '--report', $report, '--')
$profile = @('--device', 'cpu', '--inputs', $inputs, '--vocab', $vocab,
             '--gguf-dir', $split, '--gguf-gsq-rco', '--gguf-expert-cache',
             '--gguf-long', '--gguf-context', '32768', '--max-new-tokens', '32',
             '--document-file', "$run/full32.txt", '--prompt', $question, '--verify-reset')
& python -B $runner @job ./target/release/examples/qwen4.exe @profile
if ($LASTEXITCODE) { throw "Check $report" }
```

Without `--gguf-long`, existing GGUF defaults remain at 32 positions,
five-token chunks and a 5 GiB payload budget. This CPU recipe uses an explicit
GGUF context and the authenticated base GSQ-RCO profile. It uses chunks
of up to 64 tokens and an 8 GiB payload budget. The context includes the
publisher's chat template and the entire requested generation allowance.
Greedy generation may stop early. The final sampled token is only forwarded
when the model must make another decision.

## Document contract

Use `--prompt` for a single question and `--document-file` for up to 1 MiB of
UTF-8 text. Separate each passage with an empty line. The wrapper assigns
one-based IDs in file order, including for duplicate passages. It normalizes
CRLF and an initial UTF-8 BOM and retains indentation. A full prompt that
would exceed its budget fails before reading weights. The JSON report
includes source IDs, generated text, decision hashes, prompt length, timing,
expert reads and the memory plan. A citation only identifies a passage. Check
the answer against that passage.

## Measured CPU results

On the Ryzen 9 7950X with eight Rayon threads and the 512 MiB expert
cache, a 32,736-token code prompt returned `32 [S87]` and stopped at EOS.
The budget allowed 32 decisions. Seven output tokens and EOS used eight.
Both paged passes matched the dense logits at every decision, ordered
routes, QSA selections, read counts and final cache state.

| Windows CPU run | Prefill tokens/s | Decode steps/s | Peak Job memory |
| --- | ---: | ---: | ---: |
| [Dense](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/b-32/metrics.json) | 6.38 | 2.15 | 5.34 GiB |
| [Paged, first and reset](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/opt-32/metrics.json) | 6.06 / 6.12 | 1.72 / 1.78 | 4.08 GiB |

Peak memory fell 23.5%. Each paged pass still needed about 90 minutes
before the first answer. Host load varied. The [paired window timings](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/aggregate-timing.json)
show a 14.3% lower median for 64 rows near 32K across six pairs.
That gain did not carry through the full prompt. Expert setup outside
file reads rose from 301 seconds to 1,130 and 1,311 seconds. The cause
remains open.

The [full 64K run](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/opt-64/metrics.json)
processed 65,504 prompt tokens and returned `248044 [S304]` twice. All
13 decisions, routes, selections and cache state repeated exactly after
reset. Peak Job memory was 5.52 GiB. Prefill reached 4.77 tokens/s and
decode 1.17–1.18 steps/s. Each pass took about 3 hours 49 minutes.
The seeded boundary check separately verified refusal and rollback.
At that revision the estimator put 128K and 256K above 8 GiB without
expert caching. The [updated plan](RESIDENT_CUDA.md#native-128k-on-the-rtx-4090)
fits 128K without that cache. CPU-only execution at 128K remains ungraded.

Full F32 input preserved all 12 exact answers and citations, including
three absent-answer controls. The [retrieval trial](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01/retrieval-final.json)
cut median cold time from 628 to 159 seconds in development and from
638 to 162 seconds on holdout. It omitted a required source in each
two-file question, scoring 3/4 and 7/8. The CLI therefore keeps whole
documents and rejects the experimental retrieval flag.

The [F16 KV prototype](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/half-readback.json)
at tree `a60a825f` retained all 12 answers and citations. All 12 logit
traces changed. The 32K run returned `32 [S87]` with identical state and
outputs on replay. Peak Job memory fell from 4,380,991,488 to 3,717,226,496
bytes (15.15%). F32 is still the default.

For the CPU CLI, append `--gguf-kv-f16` to the profile above to opt
into half-sized key and value pages at 65 to 65,536 positions. The
[small production run](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1cpusmall/comparison-kv.json) matched
the cited answer and reset. The full paired memory and quality comparison
on this build is pending. See [the precision limits](RESIDENT_CUDA.md#choosing-kv-precision)
before using F16 for cited answers.

## Verification boundaries

Immutable 64-row KV pages share sealed history across a speculative forward.
Appending copies at most one partial page per indexed layer. The QSA selection
gathers head-major keys and values into reusable scratch. Empty softmax groups
can be skipped when sparse. Occupied groups retain their original eight-lane
fold and ordered F64 accumulation. Exceptional scores or values keep the
dense path.

The local [run directory](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01)
keeps frozen inputs, compiler identities, native logs and Windows Job reports.
Seeded 64-token windows exercise offsets, failure rollback and timing. A real
prompt run starts from an empty session and processes every token in order.

---
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=describe the bounded GSQ-RCO CPU document and KV profile
AI-edited: 2026-12-14 | agent=Codex/root | task=cleanup | change=separate measured full prompt and seeded window results
AI-edited: 2026-12-14 | agent=Codex/root | task=closeout | change=record 64K replay and retrieval rejection
AI-edited: 2026-12-14 | agent=Codex/root | task=work | change=separate the retained CPU F16 experiment and the F32 resident comparison
AI-edited: 2026-12-15 | agent=Codex/root | task=qwen4-adaptive | change=link the extended resident GPU boundary
AI-edited: 2026-12-15 | agent=Codex/root | task=qwen4-128k | change=separate historical CPU results from current admission
AI-edited: 2026-12-15T17:05:42-05:00 | agent=Codex/root | task=qwen4-storage | change=separate the CPU prototype and current CLI checks
