# Qwen4 GSQ-RCO on Windows CPU and CUDA

Use `--device auto` to place the [pinned GSQ-RCO pair](CPU_ADMISSION.md)
on the available hardware. CPU remains the CLI default. The native text
example accepts up to 131,072 positions with `--gguf-long`, including the
entire generation budget. It keeps the same tokenizer, chunk boundaries,
packed weights, selected KV precision and greedy rule across placements. Q4_K_M keeps
its [short hybrid profile](HYBRID.md).

For large inputs, start with F32 and `--device auto`. Try
[expert streaming](#streaming-packed-experts) if some routed layers
are on CPU. Consider [F16 KV](#choosing-kv-precision) for memory savings
through 64K when exact F32 decisions are unnecessary.

## Adaptive placement and exact prefix reuse

Choose the smallest context that fits the prompt and answer. Use 6,144
for the document suite. For large documents, try 32,768 or 65,536 before
[128K](#native-128k-on-the-rtx-4090). At 131,072 positions the maximum input
is 131,040 tokens with a 32-token allowance or 130,816 with 256.
Include all prompt framing. A larger limit can leave less room for GPU
experts and slow down even short prompts.

| Request | Execution |
| --- | --- |
| `--device cpu` | Keep the model on the host. No CUDA build is needed. |
| `--device auto` | Use CUDA when available and the estimated base fits. For GSQ-RCO, assign as many complete routed layers as fit, starting at block zero. Other routed layers run on CPU. Q4_K_M keeps routed experts on CPU. |
| `--device auto --gguf-vram-mib 10000` | Apply a lower limit to the estimated device allocation. Read the actual plan from the report. |
| `--device cuda --gguf-resident-experts` | Require all GSQ-RCO experts on CUDA. There is no CPU fallback. |
| `--device cuda` alone | Explicit shared offload for the short profiles. |

After creating the CUDA device, the planner reserves 2 GiB of the measured
free VRAM. It budgets fixed weights, live and tentative cache, at least
3 GiB of workspace, then packed experts and their shared codebooks.
The optional limit applies after the reserve. Both limits are estimates.
Other processes, the driver and allocator can change the available space.
If the device is unavailable or the base exceeds the budget, automatic
mode selects CPU. Check `device`, `device_request` and `placement` in the
JSON output. A placement that has already begun must succeed or return
an error. The automatic path excludes sidecars and CPU expert caches.

For multiple questions about one document, add `--gguf-reuse-prefix` to
`--requests-jsonl` in a **single trusted stream**. Include the complete
document and question in each record. The session saves one checkpoint
at a 64-token boundary, leaving 64 to 127 prompt tokens for the first
decision. A fresh checkpoint requires at least 128 prompt tokens. Reuse
requires identical prefix token IDs and at least one remaining prompt token.
A changed prefix discards the saved state. The checkpoint contains prompt
state only, with sealed pages shared between the live sequence and the
checkpoint. Generated answers and decision logits are never reused.

The report's `prompt_cache` gives reused, computed and retained token counts.
Prefill throughput uses computed tokens. For a cold check use
`--verify-reset`, which regenerates from token zero and compares every
decision digest and the answer. Library callers opt in with
`Model::with_prompt_reuse` before placement. Use
`Session::reset_for_next_prompt` between related requests and
`Session::reset` to discard the checkpoint. Omit the flag for isolated
requests or use separate sessions across trust boundaries.

## Run one question or reuse one load

In the original checkout use the [MSVC, SDK and CUDA settings](HYBRID.md#run).

```powershell
cargo build --release --locked --offline -j 2 -p candle-examples --example qwen4 --features cuda
```

Use the pinned config folder, vocabulary, text file and its sibling
`ngram` directory. Launch only when the 4090 has room.
The qualification runner required 21 GiB of free VRAM and 22 GiB of free
host memory, a 20 GiB Windows Job and more than 2 GiB of free VRAM at each
sample. The 8 GiB CPU payload plan covers a different allocation boundary.
A direct shell launch does not enforce a Windows Job.

```powershell
$root = 'D:/Compact_Evidence/candle/runs'
$gguf = 'D:/Models/Qwen4-35B-A3B/gguf/0742705378427bf2655f4cfbbfa4cc1a03d37a97/GSQ-RCO'
$exe = 'target/release/examples/qwen4.exe'
$env:RAYON_NUM_THREADS = '8'
$env:CUDA_VISIBLE_DEVICES = '0'
$opts = @(
  '--device', 'auto', '--gguf-gsq-rco',
  '--gguf-dir', $gguf, '--gguf-long', '--gguf-context', '6144',
  '--max-new-tokens', '32', '--inputs', "$root/qwen4-ple-bootstrap-20261204/delivery/inputs",
  '--vocab', "$root/qwen4-cpu-tokenizer-20261204/tiktoken.model"
)
& $exe @opts --prompt 'What is 6 times 7?'
```

For this PC the [local launcher](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/Ask-Candle.ps1)
checks the executable, tokenizer, bridge and Windows Job runner. It uses
automatic placement and a 20 GiB Job with a two-hour limit. The native
example remains the portable entry point. The launcher requires this
machine's retained build and asset paths.

From PowerShell 7 or Command Prompt, run the following from the launcher's
directory. Running [Ask-Candle.cmd](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/Ask-Candle.cmd)
without arguments opens the interactive mode and sets the answer budget to
256 tokens. A blank line exits. Use `-QuestionsFile questions.txt` for one
question per line or `-Question 'What is 6 times 7?'` for one request.

```powershell
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -MaxNewTokens 256 -Stats
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -DocumentFile notes.txt -Context 32768 -ReusePrefix -Stats
.\Ask-Candle.cmd -Interactive -DocumentFile notes.txt -Context 131072 -StreamExperts -ReusePrefix -Stats
```

Above 65,536 positions this PC's launcher defaults to `-VramMiB 20000`
in automatic mode to leave space for growing state within its Windows Job.
To reproduce the 128K placement directly, pass `--device auto`,
`--gguf-vram-mib 20000`, `--gguf-long` and `--gguf-context 131072`.
Use `--gguf-reuse-prefix` for related JSONL requests. The Rust CLI alone
plans against free VRAM unless given a lower limit. To match the
streaming trial add `--gguf-stream-experts` (`-StreamExperts` in the launcher).
Avoid forcing full residency at 128K on a 24 GiB card. The launcher's
two-hour limit includes any cold replays requested by `-VerifyReset`.

Use `-VramMiB` to reduce the estimated automatic allocation. For explicit
CPU execution use `-Device cpu` with up to 32 generated tokens. The native
option `--max-new-tokens` defaults to 4 for ordinary prompts and 32 with
`--document-integer`. An explicit value wins. The PowerShell launcher
defaults to 32. Automatic and fully resident GSQ-RCO with `--gguf-long` allow up to
256. If the budget runs out, the JSON stop reason is `max_new_tokens`.
The text launcher also warns on a truncated response.

For repeated questions with the native CLI use `--requests-jsonl requests.jsonl` instead of
`--prompt`. Use `--requests-jsonl -` to read UTF-8 lines on stdin. The
program flushes one JSON report per request. The first request pays for
authentication and placement. By default every request starts at position
zero with a fresh cache. There is no chat history. Close stdin to release
the model. Use `--verify-reset` for a second exact run of each question.

```jsonl
{"prompt":"What is 6 times 7?"}
{"prompt":"Which constant is defined?","document":"const LIMIT: usize = 17;"}
```

Use the [document format](LONG_CONTEXT.md#document-contract) for cited
answers. Each record contains a nonempty prompt and an optional document
string. Paths, unknown fields and empty lines fail. Oversize requests fail
without truncation. Earlier complete responses survive a later input error.
This mode excludes sidecars and recording raw logits. CPU expert caching
and prefix reuse cannot be enabled together.

## Ask for a single cited integer

Use `--document-integer` for a question with one integer answer. Supply
`--gguf-long` and either `--document-file` or a `document` on every JSONL
request. Type the question without extra format instructions. Candle adds
the [tested wording](#single-value-document-answers) before tokenization,
checks the complete prompt against the context and reports
`document.requested_format` as `cited_integer`. A missing document or
oversize prompt fails. The flag does not constrain decoding, rewrite an
answer or check whether a cited source supports it. For multiple values,
explanations or an existing answer convention, leave it off.

The first command uses the native options above from the checkout.
It reads the sample in the [local launch directory](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact).
Run the second command in that directory.

```powershell
& $exe @opts --document-file "D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/bulletin.txt" --document-integer --prompt 'How many seats does the Harbor branch reading room have after inspection?'
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -DocumentFile .\bulletin.txt -DocumentInteger -ReusePrefix -Stats
```

The launch directory includes [the sample bulletin](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/bulletin.txt).
The seat question returned `61 [S5]`. Asking how many envelopes are
stored off site returned `UNKNOWN`. Run both as a local check with
`-QuestionsFile .\questions.txt` in place of `-Interactive`.

## Placement and arithmetic

The model authenticates the two files in parallel, with one SHA-256 per
open handle and two halves of a 1 MiB scratch buffer. It validates the
inventory and reads each resident routed matrix once for placement.
In the fully resident configuration, across 40
blocks, 120 packed matrices take 12,108,955,648 bytes. Six IQ codebooks
take 33,792 bytes. The gate and up projections share the same Q8_K
activation. The down projection consumes the gated result. Selected experts
are read directly from the original packed bytes in router order. No
routed weights are read from disk during forward or reset.

The device also handles shared Q8_0 and residual projections, the Q6_K
output head, PLE hashing and convolution, dense projections, router scores,
selected attention and recurrent scans. A sealed KV page lives on the GPU.
Only the open tail keeps host rows for a transactional append. The GDN
filter, query and key normalization and recurrent state
stay on device through each scan. CUDA preserves the signed first-maximum
rule, nearest-even activation rounding, CPU dot-product lane order and
ordered F64 softmax denominator. See [implementation sources](SOURCES.md#qwen4-hybrid-cuda-provenance).

The host still tokenizes, reads selected rows from the 40,960,917,696-byte
BF16 n-gram table, ranks routes, computes host-sensitive sigmoid gates and
combines residuals. After placement, allocation and execution errors
propagate. There is no silent change of experts or quantization. The 16 GiB
static weight limit excludes cache, workspace, context and driver overhead.

## Native results on the RTX 4090

These [Windows measurements](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/summary.json)
use local changes over `9fbc2995`. The starting working files already
contained Qwen4 edits. CUDA binary SHA-256 prefixes were `4f6ed656c679`
on entry and `71550e203d2c` after the changes. Both native builds used
the same pinned GSQ-RCO split and BF16 n-gram table. Startup authenticates
about 56.5 GB of data. The twelve-case run paid 29.44 s for authentication
and placement on the first request. Keep one process open to amortize it.

[Three alternating pairs](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/measured2.json)
used the same 85- and 107-token Rust answers and a 5,048-token code input
with a 15-token answer. Medians exclude startup. All generated token IDs,
decision digests and stop reasons matched. A win means higher throughput
or lower time or memory for the same pair.

| Metric | On entry | Updated | Wins |
| --- | ---: | ---: | ---: |
| Rust decode, tokens/s | 18.88 | 31.23 | 3/3 |
| Code decode, tokens/s | 16.06 | 23.85 | 3/3 |
| Code prefill, s | 43.60 | 39.14 | 3/3 |
| Board memory increase, MiB | 16,014.00 | 14,118.00 | 3/3 |
| Peak Windows Job, GiB | 16.53 | 14.54 | 3/3 |

The three-request run used a median 2.06 Wh across the board,
down from 2.55 Wh, including startup. These are samples for the entire
desktop, excluding host power. Unrelated tasks varied across runs.
CPU time stayed near 171 process seconds. A single run can vary.

The timing pairs exclude reset. All 210 decision digests and output IDs
also matched separate runs with exact reset. The two Rust responses do
not satisfy a strict numeric-only format.

The packed Q8 projections keep intermediate values on the device and
reuse encoded activations. Attention reads selected groups from sealed
device pages. The CPU now sorts only the top experts after selection.
It batches adjacent indexer queries only where the underlying matrix
kernel preserves reduction order. Each score sees just its causal groups.
The [resident trace](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2trace/log.txt)
matched 42 ggml logit rows, 1,680 ordered routing rows and the 480+32
CPU digest. Exact reset and rejected-input rollback passed.

The [transfer counters](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/traffic.json) cover prefill and
generation, excluding placement and reset. For the code request they
went from 48.81 to 48.78 GiB of logical payload. KV uploads were
only 0.43% of the updated total. For the 64K tokenizer question, the
same counters showed 631.6 GiB on the cold request and 1.08 GiB on a
prefix hit. These numbers count transfers over time. They do not measure
peak memory or physical PCIe traffic.

### Placement and document reuse

[Four short questions per mode](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/placement-comparison.json)
and the [additional budget trials](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/budget-score.json)
matched all 23 CPU decisions in every placement. One run per mode,
19 decode steps each. The prefill columns show medians for two hits
and their cold replays after reset. GPU modes ran on one RTX 4090.
A lower budget limits model placement. It cannot simulate the speed
of a different GPU. Board MiB measures the sampled increase across
the desktop. CPU and desktop activity varied.

| Estimate limit | Routed layers on GPU | Decode, tokens/s | Hit, s | Reset, s | Board MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU build | 0 | 3.87 | 10.486 | 27.578 | — |
| 5,120 MiB | 0 | 4.40 | 6.314 | 14.553 | 2,409 |
| 6,144 MiB | 4 | 4.66 | 5.800 | 13.318 | 3,266 |
| 10,000 MiB | 18 | 10.13 | 3.474 | 7.859 | 7,428 |
| 14,336 MiB | 32 | 12.67 | 1.724 | 4.093 | 11,474 |
| Automatic | 40 | 30.74 | 0.645 | 1.422 | 13,970 |

The [placement calculation](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/budget-cases.json)
independently sums 120 tensor lengths from the GGUF header and charges
each product table once. At 10,000 MiB it predicts 18 routed GPU layers
at 512 positions, 17 at 6,144, 13 at 32K and eight at 64K. Only the
512-position row was measured at that budget. Request the smallest
context that fits to leave more room for experts. Zero routed layers on
CUDA means shared work still runs on the board.

The [12 full-input cases](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2dozen/independent.json)
returned all nine cited answers and three `UNKNOWN` controls, matching
91 CPU decision digests, EOS and cold reset. Median prefill was
32.24 s, with 18.9× speedup comparing median prefill times with
the recorded CPU run. Across requests, prefill reached 142.1 tokens/s and
decode reached 28.2 steps/s. Median time to the first token was
34.07 s. The launcher prints each answer at completion.
Peak Job memory was 14.60 GiB. At least 8,414 MiB remained free
on the board. Different desktop loads can affect these comparisons.

A [code follow-up](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2code/comparison.json)
reused 4,928 of 5,026 tokens. The same `1024 [S40]` answer took
0.646 s to prefill on a hit and 33.745 s on a cold replay.
A [five-question development session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2follow/followup.json)
scored 4/5. The absent-constant response began with `UNKNOWN` and added
prose until it hit the 32-token limit. That counts as a failure.
Its three hits had median first-token latency of 0.764 s.
After an edit to `max_shards`, Candle recomputed the document and
returned `3 [S26]` in place of `1 [S26]`. Prompt reuse cannot
accelerate the first question about a new document.

In a [30-request session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2daily/checked.json)
without the extra verification replay, every generated ID, stop and
all 442 decision digests matched the separately reset-checked runs.
This comparison includes their errors. Each of the four document changes
or initial loads started at zero. The other 26 questions reused a prefix.
For the 12 hits on the 5K code document, median first-token time was
0.622 s and median completion was 0.853 s including answer generation.
These timings exclude verification, terminal display and user input.

### F32 context and quality limits

These [32K](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2long32/match.json)
and [64K](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2long64/match.json)
inputs each reserved 32 answer tokens. All 40 expert layers ran on
the 4090. The first prompt at each length matched its CPU token IDs,
full decision digests (8 and 13), positions, answer and EOS. The
reset column measures a replay from position zero with the model still
loaded. Job and board measurements overlap and should not be added.

| Context | Input | Answer | Prefill, s | Reset prefill, s | Decode, tokens/s | Job GiB | Board MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 32,736 | `32 [S87]` | 258.52 | 228.83 | 23.89 | 16.11 | 15,735 |
| 64K | 65,504 | `248044 [S304]` | 499.94 | 425.27 | 25.42 | 18.24 | 17,637 |

A second question over the 32K document reused 32,640 tokens,
computed 92 and returned `26 [S68]`. Prefill took
0.651 s versus 222.68 s on its exact cold replay.
In a [second 64K session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2warm64/reuse.json)
the order was a new question about `q8.rs` followed by the original
tokenizer question. The new question returned `256 [S314]`. The tokenizer
question reused 65,408 tokens and computed 96. Prefill took
0.738 s versus 450.12 s after reset. All 13 decision digests matched the
CPU and the previous uncached CUDA run. Both requests reset exactly.
These are individual retrieval checks over a fixed source collection.
They do not establish general long-context accuracy.

### Native 128K on the RTX 4090

The [Windows build](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/summary.json)
with CUDA executable `77bec4043db7` uses F32 KV and 64-token chunks.
The [two frozen questions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-frozen.json)
share 716 excerpts. Their answers refer to different sources near tokens
40,243 and 113,751. Each [native result](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1long0/proof-wide.json)
matched the answer and citation, stopped at EOS and reproduced every
decision after a full reset. Input lengths include prompt framing.

| Input | Reused | Answer | Prefill, s | Reset prefill, s | Decode, tokens/s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 131,040 | 0 | `248044 [S304]` | 2,884.93 | 2,997.96 | 7.53 |
| 131,038 | 130,944 | `4 [S658]` | 2.028 | 2,931.90 | 11.80 |

The first request took 48.5 minutes to its first token including
startup. The next took 2.06 s with a prefix hit and 94 new input
tokens. The launcher prints at completion. A full cold replay is
additional verification time. The two-hour interactive timeout applies
to the entire session. The qualification Job allowed five hours for
three full prefills, including two resets, and finished in
2.46 hours.

Automatic placement with a 20,000 MiB budget kept 32 routed layers on
CUDA and eight on CPU. Peak Job memory was 19.10 GiB under the 20 GiB cap.
The sampled board increase peaked at 18,043 MiB with at least
5,217 MiB free. The process released the device after exit.
On the [5,048-token check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1preface0/proof-wide.json),
this placement took 96.43 s to prefill. Setting the smaller 6,144-position
limit let all layers fit and took 32.63 s on the same input.
Use 128K only for requests that need the extra space.

The [payload calculation](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-bound.json)
charges the selected expert bank plus a full expert for temporary reads.
The packed output head loads before any routed bank. The plan retains
its forward scratch and charges the larger of attention and expert
workspace. The 128K plan needs 8,328,533,520 bytes without reuse and
8,572,153,368 with it, leaving 17,781,224 bytes below 8 GiB. A 512 MiB
CPU expert cache without reuse needs 9,402,275,344 bytes and is refused.
The [earlier estimate](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/growth.json)
assumed that two whole banks and the head input buffer were live together.

The [CUDA group record](../../candle-transformers/src/models/qwen4/gguf_attention_cuda.rs)
keeps an eight-bit lane mask. Through 65,536 positions it uses 11 bits
for the 32-position group and 13 for the compact score index. Above
that it uses 12 bits for each, rejecting more than 4,096 occupied groups.
The pinned sparse selection fits. The [index check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-mask.json)
exercises every position. The GPU attention tests match CPU at the
64K transition and final 128K position. The [CLI checks](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/wide1refusal/results.json)
reject 131,073 positions or a 131,040-token prompt with 33 requested
tokens before loading weights. At 256K the checkpoint plan alone would
require 14,777,101,848 bytes and the encoding would also need to change.

There is no full CPU logit reference for these two 128K prompts.
The [separate llama.cpp comparison](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/../qwen4-128k-screen-20261215-01/session-de90910739f34056ae05c4dd0f788416/first.json)
had the same first prompt IDs and exact answer. Its Q8_0 KV run took
18.62 s for prefill. The [separate 256K test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/../qwen4-256k-screen-20261215-01/session-331258f76d1c467ebf7a02662b8e5c6d/result.json)
used 262,112 input tokens and took 41.26 s for prefill. Those results
use different kernels and cache precision. These retrieval checks do not measure broader quality.

The [short regression checks](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/model-readback.json)
on `77bec4043db7` matched all 210 decisions for the Rust and code sample,
91 CPU decisions across the 12 original cases and 57 decisions across
13 cited-integer prompts. All three comparisons included exact reset.
The [CUDA trace](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1trace/log.txt)
passed all 42 ggml logit rows, 1,680 ordered route rows, the 480+32
comparison and rejected-input rollback. The ordinary 30-request stream
matched all 442 earlier decisions including known misses. Its 12 code
hits had median first-token latency of 0.625 s and completion in
0.846 s. A single Rust decode replay measured 39.44 tokens/s.
The alternating timing pairs above retain their original binary identities.

### Streaming packed experts

Use `--device auto --gguf-stream-experts` when some GSQ-RCO expert
layers would otherwise run on CPU. The [tested binary](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/summary.json)
is `e48d4b620818`. The placement estimate includes a single
110 MiB device buffer and the IQ grids. For each projection Candle
reads only selected packed experts once per batch and maps the results
back to the original route order. All three projections share the same
buffer. A fully resident model skips staging. If the base plus buffer
cannot fit, automatic placement stays on CPU. Check `placement.streamed_layers`,
`stream_bytes` and `cuda.first.streamed_weight_bytes`. The last counter
is cumulative, so subtract `cuda.before.streamed_weight_bytes` per request.
Library callers can use `Model::into_streaming_cuda`.

At a 20,000 MiB budget and 131,072 context, both paths kept 32 routed
layers resident. Only the remaining eight changed execution. The following
5,048-token input and its follow-up preserved all 26 decision digests
and exact reset. The [18,000 MiB run](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1reduced/comparison-kv.json)
kept 25 layers resident and streamed 15 with the same results.

| F32 with 128K placement | Prefill, s | Reset prefill, s | Decode, tokens/s |
| --- | ---: | ---: | ---: |
| [Stream](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1screen/comparison-kv.json) | 63.65 | 58.12 | 17.48 |
| [CPU split](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1reference/comparison-kv.json) | 89.68 | 94.96 | 16.69 |
| [Stream repeat](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1repeat/comparison-kv.json) | 63.18 | 60.62 | 18.43 |

On the [full 128K pair](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1full/comparison-kv.json),
first prefill fell from 2,884.93 to 1,745.84 s
(39.5% less time). The first token including startup
took 29.5 minutes. The second question reused 130,944 tokens
and took 1.44 s to first token. Both answers, citations, EOS and
all 21 decision digests matched the [F32 reference](#native-128k-on-the-rtx-4090)
and reset. Cold replays took 1,832.99 and 2,002.71 s
for prefill. Peak Job memory was 19.04 GiB. Board use rose by
19,375 MiB with 4,061 MiB free at the lowest sample.
The Job exited with zero active processes. Free VRAM returned to
within 379 MiB of its starting level on the shared desktop.
The [all-streamed test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1transfer/transfer.json) sent all 6,160
routed batches through this buffer. It preserved 42 ggml logit rows,
1,680 ordered routing rows, the 480+32 digest, reset and refusal rollback.

### Choosing KV precision

Use F32 for reference decisions. When memory matters, `--gguf-kv-f16`
(`-F16Kv`) halves the storage for attention keys and values from 65 to
65,536 positions. Use it with `--gguf-long` and GSQ-RCO. It saves
1.25 GiB of KV capacity at 64K. CUDA widens stored values on read.
Library callers can select `KvStorage::F16` in `Model::open_gsq_rco_with_kv`.
Keep this opt-in. Rounding changes logits and can change answers.

On the [earlier F16 build](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/compact/rejected-128k.json) `6d1fe28193b3`,
the 12 complete questions, 13 cited-integer cases and 32K answer matched
F32 text. All 91 short and eight 32K F16 digests matched the F16 CPU
reference. At 128K it returned `4 [S558]` twice for `4 [S658]`.
The current CLI and library reject F16 beyond 65,536. The current F16
checks cover the [small CPU run](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1cpusmall/comparison-kv.json),
[launcher](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/half/proof.json), CUDA page edges and refusal.
Full F16 replay and a 64K quality check remain open.

### Timing admission for fresh prompts

Use [resident_experts.py](../../tools/qwen4/resident_experts.py) from the Windows
Job driver. Keep the numerical CLI independent. Supply reviewed baseline and
candidate Git trees separately from trusted build receipts. Each receipt needs
`base` (the same reviewed commit), `tree`, `exe`, `exe_sha256` and
`settings_sha256` covering the same toolchain, features and build options.
Keep binaries at distinct immutable paths. A prior executable hash alone
cannot establish source equivalence.

For each role, call
`timed_run(base, trees, builds, role, uuid, launch, job_report, capture_path, desktop_pids=reviewed)`.
Key both mappings by `baseline` and `candidate`. The owner callback
`launch(exe, uuid)` must return a context manager yielding the bounded
Python runner process, selecting that device and writing a fresh merged
log at the supplied path. Keep the same frozen inputs and flags. Read
the terminal Job JSON via `job_report()`. Use Python 3.11+, psutil and
nvidia-smi. Admit only reviewed desktop PIDs. The guard samples at roughly
one-second intervals and rejects gaps over five seconds. Sampling cannot
exclude shorter interference.

Retain the returned records. Grade the captures independently first.
Call `prefill_win(control, trial, control_row, trial_row)` for each cold
pair. An exception invalidates the comparison. A false result stops the
screen. Neither outcome invalidates separately established numerical parity.
The [model-free controls](../../tools/qwen4/test_resident_experts.py)
exercise admission, contamination, Job release and capture substitution.

### Residual buffer trial at d723c82c

The [host buffer trial](D:/Compact_Evidence/candle/runs/qwen4-prefill-d723c82c-01/summary.json)
kept the CPU sigmoid and reused normalized inputs and Q8 gate readbacks.
The first dev-blocks timings were 129.18 and 33.14 s. The control
executable came from a build at 9fbc2995 without proven equivalence
to d723c82c. This pair cannot establish a regression or a speedup.
The reset replays took 30.05 and 34.29 s. The first-pass outlier remains
unexplained. The patch stays outside the runtime.

The separate 12-case replay preserved all 91 decisions and exact reset.
Median first token was 33.05 s and 79 decode steps took 5.18 s. Another
GPU workload started after admission. The Windows Job closed cleanly but
device-wide free memory did not recover to the starting level. Exclude
this run from speed comparisons. The six-second Nsight sample is diagnostic
only. Its Job forced cleanup of two remaining processes and exited 125.

### Final F32 controls on this build

On `e48d4b620818` the [12 complete questions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1default/independent.json)
kept all 91 CPU decisions, including three `UNKNOWN` answers.
The twelve distinct documents used one authenticated load without prefix
reuse. Median prefill was 31.13 s. Median time to the first token was
31.79 s including the first request's setup cost. Short answers averaged
31.21 decode steps/s.

Use `dev-blocks` as the prefill control. Its 5,048 prompt tokens took
32.196 s to prefill. The 15 decode steps averaged 30.80 steps/s.
Prefill and decode together transferred 48.78 GiB of logical payload,
including 0.43% KV uploads. These are first-pass counter differences,
excluding placement and reset. Separate GPU wait time from copies before
choosing a change. See the [replay checks](#reproduce-the-comparison).

The [13 integer cases](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1ordinary/comparison-kv.json)
kept 57 decisions. All 210 [Rust and code decisions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1speed/comparison-kv.json)
matched the earlier F32 run, including its formatting mistakes.
Decode measured 39.32 and 39.57 tokens/s on Rust and 31.19 on code.
The [32K check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1original32/comparison-kv.json) kept all eight decisions and
returned `32 [S87]` after 224.86 s of prefill.
These runs checked cold reset. The earlier 64K measurements belong
to their original binary.

### Short-answer controls

On [14 short prompts](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2numbers/numbers-canonical.json),
all greedy IDs matched pinned ggml with five-token reference batches.
317 of 321 decision digests matched. A [layer-17 tie](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tie-witness.json)
changed the addition order for experts 46 and 205. Candle keeps the lower
ID first. With [64-token ggml batches](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2numbers/numbers.json),
nine of 14 token sequences matched. A [projection test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tileprobe1/grade.json)
isolated a different reduction in ggml's wider tiled kernel. These
differences are separate from the exact CPU-to-CUDA comparisons.

The [format comparison](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2style/style.json)
supports keeping the original prompt. Asking for digits improved exact format
from seven to eight of 12 fresh questions but reduced correct final
integers from twelve to ten. The XOR and remainder answers regressed.
Checking the last integer is diagnostic only. It does not make a verbose
response a valid strict answer.

### Single-value document answers

A [separate question-format trial](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2questions/question_style.json)
fixed the earlier missing-constant case. The trial excluded that case
from its score. Each of 12 fresh questions used both suffixes, regardless
of whether the value was present. Four questions used the same code
collection and eight used two new synthetic excerpts. Answers required
the exact integer and citation or `UNKNOWN`, followed by EOS. Results
include a cold replay of each request. Neither suffix changes the CLI
default.

| Question suffix | Cited | Absent | Total |
| --- | ---: | ---: | ---: |
| Give the integer and its source ID. If absent, reply UNKNOWN. | 0/6 | 1/6 | 1/12 |
| Return just the integer and its source ID, like 7 [S12]. If it is not stated, return only UNKNOWN. | 6/6 | 6/6 | 12/12 |

The score measures exact format and content together. Some control
answers contained the right number with extra prose. The result supports
the opt-in mode for single integers. General accuracy was not measured.

### Native option verification

The [earlier 64K CLI receipt](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/local/summary.json)
binds Windows executable `fb5aa874a0e8` to the same CUDA kernels
and inference code as the earlier speed comparison. That comparison changed only the example, its tests and documentation.
The [later streamed run](#streaming-packed-experts) has its own binary.

With `--document-integer`, the 12 fresh questions plus the development
case matched all manually formatted prompt IDs, 57 decision digests,
answers and stop tokens on the RTX 4090. Both explicit and default
32-token budgets passed exact reset. The CPU file path matched all seven
decisions for the seat question. A 32-token budget leaves room for the
citation. The six cited answers each needed six or seven generated tokens.

With the option off, that executable matched all 91 CPU decisions
and exact reset in the original 12-case suite. A separate 30-request
session reproduced 442 decisions including prior misses. The two 64K
requests matched all 23 decisions from the reset-checked run. The
first took 496.32 s to prefill. The second reused 65,408 tokens and took
0.736 s to prefill. This replay used ordinary operation without the extra
verification pass.

## Transfer reduction on the RTX 4090

The following sections retain the earlier 6,144-position experiments at
their original executable and input identities.

The [baseline timing probe](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xfertrace.json)
split upload, kernel submission, explicit stream wait and readback on
`dev-blocks`. For the two residual projections these costs were 0.91,
0.32, 2.14 and 2.19 seconds respectively. Synchronizing before readback
changes scheduling. The wait includes outstanding GPU work. The speed
comparison below used uninstrumented executables.

The GDN input projections share one upload. QKV and the rolling convolution
history stay on device. The CPU receives the gate and decay controls together.
The Q8 residual pair keeps its low-rank SiLU activation on device and returns
the gates and injection weights together. The shared expert now transfers
only its input and final output. Host sigmoid rounding stays unchanged.

In [three alternating pairs](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferab01-pairs.json)
the candidate won every prefill on the 5,048-token code case. Median time
fell from 46.84 to 44.03 seconds, a 6.0% reduction. The first pair was
slower for both executables. All six runs count.

The [twelve-case comparison](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferfull01-grade.json)
used the same requests, full documents, 32-token answer budget and exact
reset. Both builds matched all 91 CPU decision digests, nine cited answers
and three `UNKNOWN` controls. The runs occurred at different host loads.

| Measurement | Original `4f0970c3` | Updated `5b36e595` |
| --- | ---: | ---: |
| Mean logical transfers per request, both directions | 58.65 GiB | 46.62 GiB |
| Median prefill | 46.41 s | 40.49 s |
| Median completion, one load across 12 requests | 47.42 s | 41.39 s |
| Prompt tokens/s | 102.4 | 119.3 |
| Decode steps/s | 15.41 | 17.01 |
| Peak Windows Job memory | 15.52 GiB | 16.83 GiB |
| Peak sampled board memory increase | 15,171 MiB | 16,889 MiB |

The new run had at least 5,515 MiB free. It exited with no remaining
compute process and 142 MiB more free than at launch. Whole-board samples
including reset rose from 33.29 to 36.12 Wh. The measurements include
other applications. Transfer counters measure logical bytes. The new
profile saves time and traffic while requiring more peak memory in this run.

The [updated launcher](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferclient01/proof.json)
replayed the five short questions below with identical decisions and exact
reset. The two longer Rust answers reached 21.41 decode steps/s together,
up from 19.47. Both still added explanations. See the [current F32 controls](#final-f32-controls-on-this-build)
for the later Rust and code rates. Use the [original launcher](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/Ask-Qwen4.ps1)
to return to the earlier executable.

## Windows measurements

On the RTX 4090 with CUDA 13.3, the [timed build](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/cuda07/scope.json)
at local tree `3d51dd49` matched the [CPU captures](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01)
at `eef6cf88` on all four development and eight holdout cases. Both use
64-token chunks and F32 KV. The CPU used a 512 MiB expert cache. All
57,983 prompt IDs, 79 generated tokens, 12 EOS decisions and 91 logit
digests matched. The nine answers included the required citations. All
three unanswerable questions returned `UNKNOWN`. Every exact replay
passed. This set measures short answers about supplied documents and code.

| Run | Median prefill | Median completion | Prompt tokens/s | Decode steps/s |
| --- | ---: | ---: | ---: | ---: |
| CPU, 12 fresh launches | 608.87 s | 637.75 s | 7.90 | 3.28 |
| CUDA, 12 fresh launches | 49.85 s | 83.50 s | 95.69 | 14.71 |
| CUDA, 12 requests in one process | 45.31 s | 46.54 s | 101.79 | 14.87 |
| CUDA, just the 11 after load | 45.66 s | 45.75 s | 101.27 | 14.81 |

The table uses internal time through the final decision. Rates divide
total tokens or steps by total phase time. The first request includes
metadata, placement and authentication. Verification replays are timed
separately. Median prefill improved 13.44 times across the twelve requests.
Including process launch and exit, median time fell from 638.07 s on
CPU to 83.97 s on the 4090, a 7.60-fold speedup. Median cold shard
authentication and placement took 33.27 s. The [per-case Job results](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final07-cold-metrics.json)
include both attempts for the release exception below.

The [independent grade](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/grade07.json)
and [process samples](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final07-metrics.json)
cover 37,159,680 routed selections including reset replays, with zero
expert reads after placement. Across the batch and replays the board
averaged about 120 W and 25% GPU utilization. Sampled energy was about
41.4 Wh for the entire GPU, including concurrent desktop activity. This
excludes host energy. Replay times ranged up to 99 seconds under variable
host load. The transfer counters recorded 761,496,165,552 bytes uploaded
after placement and 750,018,781,184 downloaded. That averages 58.65 GiB
in both directions combined per pass. These are logical payload sizes.
Profiling must separate synchronization, host work and actual bus time.

In this first comparison, peak Windows Job memory was 15.74 GiB. The
largest sampled increase in board use across accepted runs was
15,307 MiB, with at least 7,009 MiB free. The two memory measures overlap.
Each accepted run exited with an empty Job and board
free memory within 384 MiB of the starting level or higher.

One [first attempt](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/cold07-hold-shape-late-sample.json)
on `hold-shape` matched CPU and exited cleanly. Board free memory was
858 MiB below baseline at 20 seconds and 252 MiB below at 69 seconds.
The [single retry](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/retry07-hold-shape/proof.json)
passed the same 20-second release test. Counting the first attempt instead
gives a median process time of 87.565 s.

The [short profile](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/profile07/log.txt)
separately checks the pinned ggml logits and ordered expert IDs and weights
on 5+1, 3+2+1 and 30 positions. The 480+32 trace matched CPU digest
`58c970e3`, including rollback and exact reset. That proof covers route
identity. The twelve-case check compares the decision logits and dispatch
counts.

The [second twelve-case run](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final08-metrics.json)
on tree `65bcd756` matched every CPU decision and reset. A loaded model
took a median 54.18 seconds for the 11 requests after startup. One
5,196-token request took 123.09 seconds. Windows and GPU utilization
include other applications. This measurement does not isolate their cost.

The [final build](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/grade09.json)
at tree `4f0970c3` matched all 91 decisions and 12 resets with the same
32-token limit. [Median prefill](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final09-metrics.json)
was 46.41 seconds, 13.12 times faster than CPU. Across the 12 first passes
it processed 102.4 prompt tokens/s and 15.4 decode steps/s. Median time
through the last decision was 47.42 seconds, or 47.22 seconds for the 11
questions after loading. Peak Windows Job memory was 15.52 GiB. Board use
rose by at most 15,171 MiB, with 7,457 MiB free at the lowest sample.
The Job exited with no active processes. Board free memory ended 56 MiB
above its starting level. [All three runs](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/load-final09.json)
recorded the same logical transfer volume per pass.

A [separate llama.cpp trial](D:/Compact_Evidence/candle/runs/qwen4-fast-9fbc2995/grade.json)
returned 12 correct answers with a median 7.87-second process time.
Only nine input token sequences matched. It remains faster for this
workload. Its results cannot establish numerical parity for Candle.

## Short questions and longer answers

In the [interactive test](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/console08/proof.json)
the CLI answered `42` and repeated the same logits after two unrelated
questions. Interactive timing starts when the first record arrives,
excluding keyboard wait. The long-input measurements used prewritten
requests throughout.

Two Rust prompts for `(3u32 << 4) + 5` hit the 32-token limit. With an
[explicit 256-token allowance](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/longer09-verify.json)
on tree `4f0970c3`, both preserved all 32 earlier decisions and produced
the correct value `53`. They reached EOS after 85 and 107 tokens in
4.73 and 5.99 seconds. Both added explanations despite the request for
only the number. The five-question check scored 3/5 on exact format,
including the repeated question. The two short warm factual responses
took 0.37 and 0.43 seconds. These results are separate from the 12-case
document and code benchmark.

The [PowerShell console check](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/text09/proof.json)
reproduced all five answers exactly in the launcher's default text view.
Submitting a blank line ended the session and released the model.

## Reproduce the comparison

Use the [original CPU captures](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01)
and a fresh output directory. The packet and all twelve CPU logs are
digest-pinned. The [Windows Job runner](HYBRID.md#run) reserves stdin for
launch, so use a JSONL file for this check. Verify its digest and GPU
availability before launch.

```powershell
# Use the 6,144-position automatic options above with all 40 layers resident.
$residentOptions = $opts
$cpu = "$root/qwen4-gsq-long-eee5ec7e-20261213-01"
$out = New-Item -ItemType Directory "$root/qwen4-resident-$([Guid]::NewGuid().ToString('N'))"
python -X utf8 -B tools/qwen4/resident_experts.py --cpu-run $cpu --write-requests "$out/requests.jsonl"
if ($LASTEXITCODE) { throw 'Input pin failed' }
$runner = "$root/qwen38-27b-text-preflight-20261127/artifacts/windows_job_runner.py"
if ((Get-FileHash -LiteralPath $runner).Hash -ne '6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9') {
  throw 'Windows Job runner changed'
}
$free = nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -or [int]$free -lt 21504) { throw 'Need 21 GiB of free VRAM' }
$job = @('--bounded','--timeout-seconds','3600','--job-memory-bytes','21474836480',
  '--minimum-available-memory-bytes','23622320128','--active-process-limit','8',
  '--report',"$out/answers.job.json",'--')
python -X utf8 -B $runner @job $exe @residentOptions --requests-jsonl "$out/requests.jsonl" --verify-reset > "$out/answers.jsonl"
if ($LASTEXITCODE) { throw 'Resident run failed' }
python -X utf8 -B tools/qwen4/resident_experts.py --cpu-run $cpu --verify "$out/answers.jsonl"
if ($LASTEXITCODE) { throw 'CPU comparison failed' }
```

The checker requires exactly 12 fresh prompts, one model load, full
residency and no prefix reuse. Both the first pass and the cold reset
must have zero streamed batches and bytes. It checks the CPU token IDs,
source coverage, citations, EOS, logit digests, dispatch and transfer
counts. It derives the first-token times and rates from the reported
milliseconds. A merged log may end with the Windows Job report path.

For the earlier forced placement, replace `--device auto` with
`--device cuda --gguf-resident-experts`. Only the eight pinned historical
reports from before streaming can omit those counters. A partial placement
or a prefix hit needs its own comparison. Check hardware admission, memory,
process cleanup and VRAM release in the separate runtime records.

---
AI-edited: 2026-12-15T22:59:18-05:00 | agent=Codex/root | task=work | change=bind Qwen4 timing evidence and separate numerical replay
