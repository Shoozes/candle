# LFM3 current status

## LFM3-1.7B single-w3 CPU parity packet

The local Windows CPU loader admits the exact shard and raw layer-0 `w3`
sidecar before constructing model tensors. It streams all other BF16 weights
to F32, skips the original dense `w3` allocation, and shares the embedding
and output table. The independent pinned teacher applies the 512-wide signed
Hadamard, Q8_0 activation quantization, and PTQ1_0 dot products at the same
projection. Both synthetic bundle policies retain their fixture bounds.

The Windows example build and 12 LFM3 Rust tests passed. The Python suite
passed 36 tests. Real-width projection fixtures exercised prompt rows and
single-row decode. The native executable verified the full real shard with
zero model tensor allocations and refused five altered admissions covering
role, precision, extent, transform and tie. The compiler and Windows Job
receipts exited cleanly. Packet verification rehashed 3,482 reference files.

The real-checkpoint Windows CPU run at `b87e9ab0` matched all five top IDs
against the packed teacher. Maximum error across 40 selected logits was
`1.43365e-5` for four prefill rows and `1.27139e-5` for one cached decode
row. The frozen limit was `0.001`. The teacher reproduced full logits on
reset. Candle reproduced the selected logits and reported one packed tensor
at 3,440,640 bytes, 285 F32 tensors at 6,852,291,584 bytes, and one shared
embedding/output table.
Both Jobs exited 0 and released their processes. The run-specific admission
verified the GenAce workers and kept the packet's resource checks. CUDA
remains held and all 24 held-out cases remain sealed.
[CPU parity receipt](D:/Compact_Evidence/candle/runs/lfm3-real-w3-cpu-parity-20261129-genace/closeout.json).

The resealed successor fixes FP32 half-neighbor rounding in the Q8_0 oracle,
requires the executing reference and oracle files in the manifest, and
checks Candle's replay winners and row count alongside the selected logits.
It verified 3,482 files and the rebuilt example passed synthetic replay.
[Successor reseal receipt](D:/Compact_Evidence/candle/runs/lfm3-cpu-proof-reseal-20261129/closeout.json).

The Windows CPU run of those exact inputs passed with 20 GiB for the teacher
and 8 GiB for Candle. Job commit peaked at 18.095 and 6.408 GiB, respectively.
All five top IDs matched across four prefill rows and one cached decode row.
Maximum error across 40 selected logits was `1.43365e-5` within `0.001`.
Reset replay, one 3,440,640-byte packed projection, 285 F32 tensors, and the
shared embedding/output table verified. Both Jobs exited 0 and released
their processes. The first preflight refused a transient Python worker before
either model started. The retry admitted only the nine verified GenAce
workers under the separately recorded lower-cap profile. CUDA stays held and
the 24-case lock matched its recorded hash.
[Lower-cap CPU closeout](D:/Compact_Evidence/candle/runs/lfm3-cb5fe2ae-cpu-20g8g-20261130/closeout.json).

The [offline CPU handoff](D:/Compact_Evidence/candle/runs/lfm3-single-w3-cuda-handoff-20261130/cpu-handoff.json)
binds that closeout and the exact Candle CPU report for the next device
comparison. It reverified checkpoint, config, and packed projection hashes.
The real packed loader now accepts a selected CPU or CUDA device while its
existing `into_model` entry point still selects CPU. The example checks
the packed storage device before reporting placement. The retained CPU
receipts cover their exact source snapshot. On the local loader candidate,
13 Windows library tests, three example tests, strict Clippy, and the
compile-only CUDA feature check at SM 89 passed. CUDA runtime parity is held.
[Loader closeout](D:/Compact_Evidence/candle/runs/lfm3-real-device-loader-20261130/closeout.json).

The independent Windows CPU bundle contains 3,447,552,116 bytes. The export
matched all 285 retained BF16 tensors byte for byte, kept the archived PTQ1_0
projection, and included the pinned tokenizer and template. The locked,
offline Windows build, 14 LFM3 library tests, four example tests and strict
Clippy passed. The two native build Jobs released their processes. The
focused Windows Python suite passed. Native admission read back the
full bundle before rejecting an invalid token and refused a modified prompt
template. Both control Jobs released. Production parity from the bundle
still needs fresh host admission. The stock census reported a concurrent
build and Python processes outside the verified GenAce worker set.
[Export closeout](D:/Compact_Evidence/candle/runs/lfm3-single-w3-real-export-20261130/closeout.json).

At published `350933ea` the offline verifier rehashed all nine bundle members,
the executable and source inputs, and the saved Candle trace. The focused Windows
Python suite passed. The refreshed stock preflight
found no competing model or build and still refused inference because 13
Python processes were running. All 13 matched the independent GenAce worker
identity check. This bundle plan awaits its own admission. CUDA is held.
[Input binding](D:/Compact_Evidence/candle/runs/lfm3-single-w3-bundle-proof-20261130/input-binding.json) ·
[Host disposition](D:/Compact_Evidence/candle/runs/lfm3-single-w3-bundle-proof-20261130/host-disposition.json).

At base `350933ea`, the unchanged single-w3 bundle exported to a
3,447,574,811-byte GGUF package. Offline readback verified all 286 tensor
extents, both pinned payload hashes, and the original prompt assets. Its
manifest and payload hashes reverified after the exporter began refusing
nested destinations, missing source receipt digests and path-bearing
admissions. The local Windows suite passed 65 model-free tests.
[GGUF readback](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-baseline-20261130/verification-final.json).

At base `350933ea`, the native Windows command admitted all 286 tensors
from the pinned GGUF package before allocating model tensors. It refused
the wrong manifest digest, a re-sealed changed template, and a misaligned
packed extent. All four admission Jobs released. The example build,
strict Clippy, 16 LFM3 library tests, and five example tests passed.
The accepted readback took 125.6 seconds and peaked at 4,665,344 Job bytes.
The separate frozen inference plan still awaits host admission. RAM and
commit headroom cleared its budget, and stock preflight refused the 13
active Python workers, all identified as GenAce. CUDA remains held.
[Native admission results](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-native-20261130/attempt-02/admission-results.json).

The GGUF CPU trace is wired and bound to the unchanged package and saved
Candle comparison. Through the regular trace command, the pinned package
passed native admission and the deliberate invalid-token control refused
before model allocation. The Job released. The Windows example build,
strict Clippy, six example tests, and the focused Python suite passed. Both
production CPU traces still require host admission.
[Trace routing receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/trace-routing.json).

At base `140727ca`, the CPU result verifier now rejects malformed host
memory counters and plan byte limits. The regression covers raw JSON
`1e400`, booleans, floats, and negative counts. The CLI leaves no result
file after refusal and accepts valid integer receipts. All 62 focused
model-free Python tests passed. Both 8 GiB plans were pending host admission
at that checkpoint, with the raw bundle first.

Recheck reproduced an offline acceptance gap for a blocked preflight with
active Python workers. The verifier now requires the stock quiet-host report,
and the ordered runner checks the same census before launch. All 21 focused
model-free tests passed. The runner refused GGUF before raw parity and left
both attempts available. Fresh stock admission reported 13 Python workers,
47.46 GiB available physical memory, and 48.82 GiB of commit headroom.
[Recheck and runner receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/runner-v3-checks.json).

Model-free Windows controls confirmed that a late admission refusal clears
staging without claiming an attempt. A harmless bounded child exited `0`
and released its process. The runner retained its Job and postflight
evidence and returned the fixture verifier's deliberate exit `23`.
[Runner lifecycle controls](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/runner-v3-lifecycle-controls.json).

The independent raw-bundle CPU run passed at 7 GiB with a 2 GiB host reserve
and eight freshly verified GenAce workers. Four prefill rows and one cached
decode row matched all five top IDs and 40 logits exactly. Reset, 285 dense
F32 tensors, one packed PTQ1_0 tensor, and the shared embedding/output table
verified. The Job exited `0`, peaked at 6.409 GiB, and released its process.
[Raw parity receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/inference-raw-7g/parity.json).

The frozen GGUF CPU Job matched the raw Job directly at all five top IDs
and 40 selected logits. Reset, 285 dense tensors, one packed PTQ1_0 tensor,
and the shared embedding/output table also matched. With eight verified
GenAce workers present, the Job exited `0` in 322.91 seconds, peaked at
6.409 GiB under the 7 GiB cap, and released its process. The 2 GiB host
reserve stayed in force.
[GGUF-to-raw parity receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/inference-gguf-7g/parity.json).

The GGUF CLI now uses the packed device loader with `--cuda`. The Windows
release build targeting SM 89 and all five CLI tests passed. The sealed 4090
plan uses the verified GGUF CPU log as its reference. The monitor recorded
device samples and verified Job cleanup with a harmless child. Stock CUDA
admission refused live Python workers before the model Job started.
[Binary receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130/cuda-binary-identity.json) ·
[Admission record](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130/admission-recheck.json).

Recheck found that CUDA verification accepted decimal byte counters in the
saved host report when their values matched integer observations. The
verifier now requires positive integers in both records. The resealed plan
keeps the same binary and CPU reference. [Verifier recheck](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130/verifier-recheck.json).

The CUDA runner now saves the sample that trips the VRAM ceiling. A harmless
Windows Job stopped and released its process when the fixture reported
17 GiB against the 16 GiB ceiling. The model attempt remains unused.
[VRAM stop control](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130/gpu-stop-control.json).

The exact CUDA executable verified the pinned GGUF manifest and all 286
tensors with GPU visibility disabled. The admission-only Job exited `0`
and released without allocating model tensors. Stock production admission
still found eight Python workers. [Native admission control](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130/native-admission-control/check.json).

## LFM3-1.7B single-w3 checkpoint admission

The model-free Windows scan verified the pinned `1da06bec6` BF16 shard,
all 286 tensor roles and extents, the original layer-0 `w3` slice, its
retained PTQ1_0 replacement, and the tokenizer and template inputs. The
candidate bind is `06d7f8b112f007991a9dc9f12a179b908ce43367ea8a6d92c07ae5927e46b343`.
It replaces one projection and keeps the shared embedding/output table.

| Weight bytes | Total |
| --- | ---: |
| Original safetensors shard on disk | 3,457,635,448 |
| Retained PTQ1_0 sidecar | 3,440,640 |
| Projected mixed export payload before container overhead | 3,429,586,432 |
| Projected F32 plus PTQ1_0 runtime weights | 6,855,732,224 |
| Shared F32 table included in runtime total | 1,048,576,000 |

The sampled Windows host had 44.99 GiB of available RAM, 46.29 GiB of
available commit and 13.25 GiB free on D:. The projections exclude cache,
scratch, loading and export transients. The process check was blocked by
existing Python processes. A fresh quiet-host check is required before a
model run. No full mixed export or inference ran. The CPU loader and
independent packed arithmetic oracle are covered by the
[frozen packet](#lfm3-17b-single-w3-cpu-parity-packet).
[Admission receipt](D:/Compact_Evidence/candle/runs/lfm3-real-admission-20261129/admission.json).

## Offline packed text fixture

The Candle-owned [offline conversion runbook](TERNARY.md) covers the
three-layer PTQ1_0 FFN fixture. Windows CPU matched the independent scalar
reference at all nine top IDs and 576 probe values. The maximum absolute
error was `3.39e-6`. The nine FFN tensors occupied 96,768 packed bytes.
The tied F32 embedding/output table was shared, and cache-limit refusal,
clear and replay passed inside the bounded Job.
[Native fixture receipt](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/verified-fixture/summary.json).
The dense probe also reproduced all 95 original BF16 smoke logits exactly.
[Dense replay](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/dense-oracle-replay/comparison.json).
The promoted CPU teacher probe reproduced the same synthetic case within
`2.21e-7` over 95 probes.
[Teacher smoke](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/promoted-reference-tiny/comparison.json).

The planner recheck bound the separately stored config and validated all 286
tensors in the retained 1.7B checkpoint. The packed CPU fixture reproduced
its prior result with the expanded arithmetic source bindings.
[Recheck](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/review-recheck/summary.json).

### Raw packed w3 and mixed FFN CPU proof

The synthetic mixed FFN keeps `w1` and `w2` dense. Candle loads raw PTQ1
`w3` through `QStorage` and `QTensor` and applies the signed Hadamard
rotation only to that projection. Both 512- and 2,048-wide inputs passed
the multi-row and final single-row checks. The independent reference uses
scalar Q8_0 blocks, round-away-from-zero integers, and FP16 scales. The
maximum absolute tolerance was `2e-4`. The tests checked short-payload
refusal, the exact packed byte count, and retention as `QMatMul::QTensor`.

The final locked, offline Windows CPU run passed all 10 LFM3 library tests,
including the separate all-packed FFN and the dense model oracle. Both the
compiler producer and the outer Job exited 0 with cleanup verified. The
mixed path is a test fixture. The public packed bundle keeps its existing
all-packed FFN contract.
[Native Job receipt](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/offline-evidence-packed-dense-regression-final.job.json).

### Mixed w3 bundle on Windows CPU

The three-layer `fixture-w3-v1` bundle exported and loaded with dense
`w1`/`w2`, raw PTQ1_0 `w3`, and a shared embedding/output table. Windows CPU
matched all nine top IDs and 576 scalar-reference logits, with maximum
absolute error `2.81e-6`. Chunked prefill, cached decode, overflow refusal,
and reset/replay passed in the same bounded run.

| Measured fixture quantity | Result |
| --- | ---: |
| Packed weights | 3 tensors, 32,256 bytes |
| Dense weights | 40 tensors, 1,883,136 bytes |
| Config, manifest, and GGUF on disk | 1,919,837 bytes |

The re-export reproduced all three bundle files byte-for-byte. The regenerated
`fixture-ffn-v1` bundle also matched its retained files and passed native CPU
parity. Windows Jobs rejected altered policy, tensor role, shape, SHA-256,
rotation, and output tie, then released their processes. The mixed bundle
remains a synthetic fixture. [Mixed run receipt](D:/Compact_Evidence/candle/runs/lfm3-mixed-bundle-20261129/mixed/summary.json).

The follow-up review found a bundle with two dense roles sharing one GGUF
offset. The native reader now rejects overlapping or out-of-bounds spans
for all roles before reading tensor payloads. The model-free source scanner
now hashes the exact shard stream from which it reads the tensor header.
The regression replaces the shard after the header read and confirms a
later plan refuses that outdated inventory. Both synthetic policies retained
their bundle bytes and CPU logits after the repair.
[Review receipt](D:/Compact_Evidence/candle/runs/lfm3-mixed-review-20261129/closeout.json).

## LFM3-1.7B FFN sensitivity

The Windows CPU pilot and RTX 4090 replay measured the pinned 1.7B teacher
and nine PTQ1_0 projections from layers 0, 12 and 23. The largest observed
pre-quantization rotation error was `4.77e-7`. The nine packed files total
30,965,760 bytes. The reference decodes them to F32 to measure quality.

| Lane | Correct out of 8 | Mean choice NLL | Job peak commit |
| --- | ---: | ---: | ---: |
| CPU teacher / PTQ1 pilot | 4 each | 1.1394 / 1.3474 | 15.51 GiB |
| RTX 4090 teacher / PTQ1 pilot | 4 each | 1.1394 / 1.3474 | 13.70 GiB |
| Official Q4_K_M CPU | 5 | 1.2954 | 1.12 GiB |
| Official Q4_K_M RTX 4090 | 5 | 1.2937 | 2.30 GiB |

The reference CUDA allocator peaked at 6.49 GiB allocated and 6.55 GiB
reserved across the teacher and pilot. The Q4_K_M CUDA run added 1,450 MiB
over the sampled idle GPU baseline. The two GPU measurements use different
counters. Both backends made the same choices as their CPU runs. A second
CPU pilot reproduced all nine packed files byte-for-byte and all held-out
scores exactly. All five final Windows Jobs exited 0 and released their
processes.

The nine-projection policy raised choice loss and lost the abstention case
that Q4_K_M passed. Layer 0 `w3` was the strongest isolated result on this
small screen and proceeded to the chat quality batch. [Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-ffn-sensitivity-20261129/summary.json).

A new generic sensitivity replay requires the [completed CPU fit seal](TERNARY.md#run-the-lfm3-17b-ffn-sensitivity-pilot)
before loading the teacher. This preflight has model-free proof. The
historical pilot and single-w3 parity packet keep their original evidence.

## LFM3 layer 0 w3 chat quality

The CPU gate reused the retained layer 0 `w3` bytes and the pinned LiquidAI
template. Eight development cases exercised the evaluator before the 24
held-out cases. An independent replay reproduced every generated token,
grade and choice score. All three lanes returned the same 20 exact answers, one
schema mismatch and three wrong values. No lane produced malformed or
truncated JSON. Choice loss is the mean NLL at the first token that
distinguishes the expected answer from its frozen alternative.

| Windows CPU lane | Exact answers | Mean choice NLL |
| --- | ---: | ---: |
| BF16 teacher with F32 arithmetic | 20/24 | 0.04848 |
| Layer 0 `w3` PTQ1 reference | 20/24 | 0.03014 |
| Official Q4_K_M | 20/24 | 0.01225 |

The candidate improved tool-result choice loss against both baselines and
regressed on parsing against both. The tool-argument loss rose slightly
against the teacher. A sensitivity check excluded three underspecified
output formats and preserved the exact-answer tie and choice-loss order.
The remaining shared failure was a signed debit extraction.

Retain the baseline precision. The candidate reduces the raw projection
payload from 31,457,280 to 3,440,640 bytes. This reference reconstructs the
projection in F32. The comparison has no native packed residency result.
The [single-w3 follow-ups](TODO.md#lfm3-single-w3-follow-ups) track the device comparison for the retained projection.
See the [terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/summary.json).

## LFM3 w3 parsing calibration

The CPU trial refit only layer 0 `w3`, using 27 answer-prediction positions
from two development parsing cases. The PTQ1 payload remained 3,440,640
bytes. Both the retained and retuned projections produced 7/8 exact
development answers and omitted the required `unit` field in the same case.
Mean parsing choice loss rose from `1.632059` to `1.637432`, driven by the
signed-debit preference under the forced JSON prefix. Both generated the
signed debit correctly. A second CPU job reproduced the payload and the
development report byte-for-byte. Both Jobs exited 0 and released their
processes.

The candidate failed development admission and baseline precision stays
selected. The 24 held-out cases remain frozen for a qualified candidate.
[Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-w3-recovery-20261129/summary.json).

The review found that this run calibrated on the sorted answer keys from
the lock, while the choice prefixes used authored key order. Future fits
consume the authored answer tokens directly. The review also tightened
development coverage and repeat subject checks. The historical refusal
still applies to the measured payload. The corrected calibration path has
model-free proof and remains unmeasured on the model.

## LFM3 two-case parsing diagnostic

On Windows CPU, BF16, retained layer 0 `w3` PTQ1 and official Q4_K_M all
generated debit `-37.50` and account `AC-007`. All three omitted `unit`
from the separate duration answer. The PTQ1 generations came from the
retained development run with the same prompt and payload. Both new Jobs
exited 0 and released their processes.

| CPU lane | Signed debit margin, authored keys | Signed debit margin, sorted keys |
| --- | ---: | ---: |
| BF16 teacher | -3.9324 | +4.1720 |
| Retained PTQ1 `w3` | -3.2251 | +3.9027 |
| Official Q4_K_M | -3.0768 | +4.1045 |

Both orders scored the same sign token IDs (`66031` and `6380`). In the
duration case every lane preferred `ms` over the alternative at the forced
`unit` prefix in both orders. The missing field is a shared generation
failure. The sign margin is sensitive to key order on these inputs.
The [required-key prompt control](#lfm3-required-key-prompt-control) addressed
the shared omission on these cases. The 24 held-out cases remain sealed.
[Paired CPU evidence](D:/Compact_Evidence/candle/runs/lfm3-parsing-diagnostic-20261129/summary.json).

## LFM3 required-key prompt control

One exact-key and type instruction recovered `unit: "ms"` on the duration
case under BF16, retained PTQ1 and official Q4_K_M on Windows CPU. All three
also preserved debit `-37.50` and account `AC-007`. Each lane improved from
one to two exact answers with zero extra keys and zero extra text. The
retained ordinary-prompt outputs supplied the controls. Both variant Jobs
exited 0 and released their processes.

Signed debit choice margins still flipped between authored and sorted key
order under the explicit prompt. The improvement is in generated schema
completeness on these two development cases. Keep baseline precision and
check broader development coverage before qualifying the prompt contract.
[Prompt and generation evidence](D:/Compact_Evidence/candle/runs/lfm3-prompt-control-20261129/summary.json).

## LFM3 prompt contract breadth

Eight fresh development cases compared ordinary JSON prompts and explicit
required-key and type prompts on Windows CPU. The lock pinned both prompts
per case, with identical facts and expected outputs.

| Lane | Exact answers out of 8 | All required fields present out of 8 |
| --- | ---: | ---: |
| BF16 | 3 → 5 | 6 → 8 |
| Retained PTQ1 | 4 → 6 | 6 → 8 |
| Official Q4_K_M | 2 → 5 | 4 → 8 |

The required-key prompt recovered the abstention fields on both cases across
all three lanes and the nested tool arguments on both Q4_K_M cases. BF16 and
Q4_K_M each gained one exact parsing answer on the case-sensitive sequence.
Both tool-result cases stayed exact on every lane. Seven paired answers became
exact and none regressed. The required-key runs had no extra fields or text.
Wrong values remained, including the loading-bay status on BF16 and Q4_K_M,
the filter tool name on all three lanes, and `Panel B` where the parsing rubric
expected `B` without requesting that normalization explicitly.

Both bounded Windows Jobs exited 0 and released their processes. Keep the
baseline precision and the original 24 held-out cases sealed. The next
qualification should use a separately authored set with explicit rules for
literal identifiers and absent values in both prompt arms.
[Paired Windows CPU evidence](D:/Compact_Evidence/candle/runs/lfm3-prompt-breadth-20261129/summary.json).

The review regraded all 48 retained answers and checked both Job terminals.
Both CPU runners now reject unmatched arms, changed expectations or common
instructions, and changes to pair order before inference. The retained
development lock passes the new check. The Windows inference receipt stays
bound to the source used for that run.

## LFM3 prompt contract qualified on Windows CPU

Eight cases authored independently of the development run used two prompt
arms per case and the same strict JSON grader. Two freezes produced the same
lock, SHA-256 `86b26af040161b7269e31c5cd683ce03f93ec5a10e871e7a75b2424efac3b22f`.

| Lane | Exact answers out of 8 | All required fields present out of 8 |
| --- | ---: | ---: |
| BF16 reference | 6 → 8 | 6 → 8 |
| Retained layer 0 `w3` PTQ1 | 5 → 8 | 5 → 8 |
| Official Q4_K_M | 6 → 8 | 6 → 8 |

On both simulated tool calls, all three ordinary lanes emitted `parameters`
where the rubric required `arguments`. The required-key prompt recovered
the wrapper and all nested fields. It also recovered the retained PTQ1
batch-result answer that hit the 48-token limit under the ordinary prompt.
The required-key answers had zero missing or extra fields, extra text,
wrong values or paired exact-answer regressions.

Use the [required-key prompt](TERNARY.md#compare-prompt-contracts-across-development-cases)
for the qualified Windows CPU structured-JSON profile. This adopts the
prompt template at the tested model, tokenizer and greedy decoding settings.
Baseline precision and the original 24-case hold remain in place. Both
Jobs exited 0, and the Q4_K_M process and numeric loopback listener were
released. [Qualification receipt](D:/Compact_Evidence/candle/runs/lfm3-prompt-qualification-20261129/summary.json).

## LFM3 offline evidence validation

The comparison regrades generated tokens against the frozen case and
recomputes choice loss from the recorded margin. Adoption requires the
selected candidate input manifest and distinct bounded terminal records.
Recovery checks the prior decision, terminal and packed payload before model
loading. The two paired prompt runners reconstruct the full lock before
dispatch, and all three evaluation commands reject occupied destinations
before work starts and publish completed outputs from a reserved run directory.

The local replay reproduced both prompt locks and regraded all 96 prompt
answers and 32 recovery development answers. The two historical recovery
launches still fail admission. Their corrected calibration path remains
unmeasured on the model. The replay left the original held-out cases sealed.
[Offline replay receipt](D:/Compact_Evidence/candle/runs/lfm3-offline-evidence-20261129/evidence.json).

## Standalone LFM3-1.7B qualification

LFM3-1.7B native BF16-storage/F32 execution qualified for the frozen
Windows CPU and RTX 4090 cases. Packet `1bf5031c` passed all six
stages and four comparisons, and every Job exited cleanly.

| Frozen case | Exact top IDs per device | Selected logits per device | CPU max absolute error | RTX 4090 max absolute error |
| --- | ---: | ---: | ---: | ---: |
| Short | 33 | 363 | 2.11446e-5 | 1.36904e-5 |
| Sliding | 354 | 3,894 | 1.05382e-4 | 2.86127e-5 |

The 354-token case crosses the 256-token sliding window. Both cases
use context 384, 16-token chunks and 11 probe columns. All selected
logits were finite and within the fixed 0.001 ceiling. The sliding
CPU Job took 20 minutes 57 seconds under its approved 30-minute cap.
The whole packet took 25 minutes 29 seconds. RTX 4090 peak sampled
device memory was 11,527 MiB.

This qualification binds LiquidAI/LFM3-1.7B revision
`1da06bec6a819da10b54c67e5c90972b46d81871`, checkout `a6dc2271`, and
the retained executable tied to draft working bytes at `ca2a29b7`.
The resource policy recorded Cargo, rustc and Python without refusing
them solely by name. RAM, commit, VRAM, competing-model exclusion and
Job cleanup remained required. [Terminal audit](D:/Compact_Evidence/candle/runs/lfm3-standalone-resource-gated-20261117/terminal-audit.json).

## Native text and audio status

The standalone preparation below predates the completed dense qualification above.

The shared LFM3 backbone has an independent CPU F32 ShortConv fixture.
PyTorch generated 18 outputs for biased, width-seven causal convolution.
Candle matched them across cached chunks of 4, 4, and 1 tokens within 1e-7.
An independent PyTorch F32 attention fixture also checks all 80 sliding
and full attention outputs across cached chunks within 2e-7. Standalone
text has a 95-logit PyTorch F32 fixture covering full prefill, irregular
chunks, single-token decode, and cache reset within 2e-6. Actual checkpoint
qualification on CPU and RTX 4090 remains open.

The offline `lfm3-text` example accepts explicit local config and safetensors
paths, input IDs and probe IDs. It reports ordered top IDs and probe logits
for teacher-forced execution. The diagnostic limits are 4,096 context
tokens, 128 tokens per chunk and 64 probe columns. For actual checkpoint
qualification, bind the files and binary to the run record and invoke the
example through the bounded host launcher.
The Windows CPU smoke test loaded a synthetic safetensors checkpoint.
Full versus chunked prefill matched all five top IDs and 15 probe logits
within 6.1e-8. An over-budget chunk was rejected.

The retained Windows CPU probe also loaded a synthetic BF16 safetensors
checkpoint and ran in F32. All 95 logits matched exactly against an F32
checkpoint made by widening the same BF16 values. Chunked BF16-input
execution retained all five top IDs and stayed within 6.1e-8 of one-shot
prefill. [Storage conversion receipt](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/bf16-storage-smoke/summary.json).

The same probe parsed and validated the released standalone config after its
size and SHA-256 matched the pinned source record. An oversized chunk was
rejected before weight access. [Config preflight receipt](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-config-smoke.json).

The published standalone Python implementation ran offline on the same tiny
BF16 fixture in F32. All five top IDs matched in both lanes. Across 95
logits per lane, maximum absolute error was `2.24e-7` for one-shot prefill
and `1.79e-7` for cached chunks of 2, 2 and 1. The actual standalone
checkpoint remains to be qualified on Windows CPU and RTX 4090.
[Reference replay](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/tiny-replay-result.log).

The parameterized offline CPU reference probe reads BF16 safetensors one
tensor at a time into the F32 model. It takes a frozen case and emits one
JSON report compatible with the Candle comparator. With the tiny fixture
and cached chunks it matched five top IDs and 95 logits within `1.76e-7`.
The report was checked with `tools/lfm3/compare_probes.py`.
[Reference probe](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/reference_probe.py).
[Comparison receipt](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/reference-probe-smoke/comparison.json).

The Candle text probe releases its source tensor map after model
construction and device synchronization, before prefill. This shortens the
lifetime of the BF16 source tensors but retains the construction-time peak.
A fresh locked/offline Windows build matched the same five top IDs and all
95 synthetic logits within `1.76e-7` of the pinned CPU reference.
[Rebuilt probe comparison](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/reference-probe-smoke/comparison-release-map.json).

Locked, offline native Windows CUDA check and build passed for `lfm3-text`.
The linker emitted `LNK4098` for `LIBCMT`. The RTX 4090 tiny BF16 fixture
matched all five top IDs and 95 F32 logits against the pinned CPU reference
within `2.21e-7`. No probe process remained. The tested binary SHA-256 was
`1215e8935dedefc71f95751835668bb9fca2b584731c0cdb93ef866be57194d5`.
[CUDA fixture comparison](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/reference-probe-smoke/comparison-cuda.json).

The released standalone tokenizer was size- and SHA-256-verified. The inert
case inventory freezes a 33-token prompt and a 354-token prompt that crosses
the 256-token sliding window, with 11 probe columns per position. Both
candidate devices use the same IDs and probe columns, 16-token chunks and
a 384-token context. The proposed absolute logit tolerance is `0.001` and
needs review before execution. The tokenizer exposes 125,033 token IDs
within the checkpoint's 128,000 embedding rows. All four case files passed
the comparator's schema and token bounds checks.
[Frozen case inventory](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-frozen-cases/inventory.json).

The inert standalone qualification draft binds the tested CUDA-enabled
probe, pinned reference sources, launch/preflight tools, comparator and four
case files. It specifies six serial model invocations and four comparisons
with one attempt and no retries. The exact checkpoint is now present on D:.
Its full SHA-256, size and safetensors header matched the pinned records.
The checkpoint binding includes the runtime inventory and the six verified
extractor commands. The review packet is sealed and inert. It requires the
exact owner grant, whole-checkpoint re-verification and fresh quiet/resource
admission before execution. Admission floors are 24 GiB available physical
memory and commit headroom, plus 14 GiB free dedicated memory for RTX 4090
stages. They give margin over the 9.66 GiB of simultaneous BF16 and F32
parameter storage during Candle load. Production peaks remain unmeasured.
Acceptance requires exact top IDs and a fixed `0.001` absolute error ceiling
on the probed logits. No production run occurred.
[Qualification draft](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-production-draft.json).
[Checkpoint binding](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-checkpoint-binding.json).
[Inert qualification packet](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-production-packet.json)
SHA-256 `f243359f37bc3b58d0157386586897eaeeb3792f9a7c0a99b013af94d149eb06`.
The prior packet remains preserved. The [snapshot receipt](D:/Compact_Evidence/candle/runs/lfm3-standalone-published-snapshot-20261115/summary.json)
identifies the active inert packet bound to the clean MoE/LFM3 snapshot.
The read-only verifier checked the full checkpoint, 24 draft bindings,
3,457 runtime files, extractor identity, canonical HEAD and absence of
the production output directory. It rejected an incorrect packet digest.
[Verifier](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/verify_standalone_packet.py).
[Verification receipt](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-packet-verification.json).

The packet controller defaults to read-only verification and left the
production output path absent in that mode. Its held execution path applies
the per-stage quiet and resource gates, aggregate deadline, bounded launcher,
GPU sampling, report extraction and stop-on-failure comparisons. The
controller's production execution path has not run.
[Controller](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/invoke_standalone_packet.ps1)
SHA-256 `422d18b312f7cb42a006371913679672fcf8cdca77c155be63a57f1957371586`.
The same controller bytes passed a separate three-stage synthetic packet
on the reference CPU, Candle CPU and RTX 4090. It captured a GPU memory
sample, recorded a passing terminal receipt, and rejected reuse of the
consumed fixture packet. The production output path remained absent.
[Controller fixture receipt](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/controller-tiny-smoke/results/terminal.json).

The reference runtime inventory binds the Python executable, the isolated
wheel files, the extracted Transformers source tree, and version and
`RECORD` identities for nine Python distributions. Base package `RECORD`
hashes identify their installed manifests. The inventory records individual
file hashes for the isolated wheels and Transformers tree.
[Runtime inventory](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/standalone-reference-runtime.json).

The Windows Job launcher ran both CPU probes against the tiny BF16 fixture.
The extractor verified the combined-log hash, successful job exit and PID
cleanup before validating and writing each report. The comparator matched
five top IDs and 95 logits within `1.76e-7`. The extractor rejected duplicate
reports and a receipt without confirmed PID cleanup.
[Extractor](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/extract_bounded_report.py).
[Bounded comparison](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/bounded-report-smoke/comparison.json).

The same Windows Job launcher and extractor passed the RTX 4090 tiny
fixture with the packet-bound executable. The job exited and its PID was
absent after cleanup. All five top IDs matched the bounded CPU reference,
with a maximum absolute difference of `2.21e-7` across 95 logits.
[Bounded CUDA comparison](D:/Compact_Evidence/candle/runs/lfm3-reference-e7200cd9/bounded-cuda-smoke/comparison.json).

Use `tools/lfm3/compare_probes.py --case CASE --reference REF --candidate GOT`
for frozen report comparison. The case fixes `vocab_size`, `context`,
ordered `tokens` and `probes`, `max_abs`, and each side's `device` and
`chunk`. Each report must match the runner's F32 JSON fields. The
comparator requires exact top IDs, checks every selected logit, and reports
max absolute and RMS differences with the three input hashes.
The retained Transformers 5.12.1 tree cannot import the pinned LFM3 module
because it lacks `use_kernel_func_from_hub_with_fallback`.

The selected outcome is reusable native Rust/Candle LFM3-Audio inference,
starting with finite TTS, then audio input/ASR. Baseline is
`87e1304638344bb4644d35ab20284824fa826c77`. Source publication and runtime
qualification remain separate.
This is a separate model capability; the completed D1 milestone stays closed.

Reviewed implementation checkpoint: `a213f04f1b404c5b404172c84223ca1776136ec2`, the published
WAV-padding repair after `6a46737c`. Review/recheck matched all seven delivery
files to the passing publication receipt and found no new code regression in
the changed parser, fixture controls or adjacent admission path. The current
reconciliation changes records only; the implementation baseline above is historical.

The five-file documentation delivery has its own exact commit/tree, clean-commit
software gate and confirmed remote result in
`D:/Compact_Evidence/candle/runs/lfm3-handoff-docs-publish-20261029-a213f04f/publication.json`.
That receipt alone establishes its publication; it does not replace the
implementation checkpoint or admit any new model, package or consumer result.

The four-record portable-evidence follow-up has its own delivery identity,
clean-commit software gate and confirmed remote result in
`D:/Compact_Evidence/candle/runs/lfm3-evidence-docs-publish-20261029-7630e31b/publication.json`.
That receipt establishes documentation publication only. The earlier missing
consumer summary was a historical review observation; the later read-only
recheck below closes that part without renewing runtime qualification.

Publication of the catalog-only reconciliation is established only by its
guarded helper's exact commit/tree, software gate and confirmed remote result in
`D:/Compact_Evidence/candle/runs/lfm3-catalog-docs-publish-20261029-2e96f6e3/publication.json`.
That delivery preserves the preceding consumer observation and conditional
handoff without rechecking live consumer state or changing qualification.

The read-only recheck at clean `main` `ea026436` matched all four publication
file hashes, the tree and guarded-log digest in that receipt. Implementation,
tests, lock and Summary Bank remain unchanged from `a213f04f`; no new Candle
implementation defect was found. The 609-pass/14-ignored software gate and
197 release assertions on each PowerShell host are retained results, not new
runs in this recheck. At that review the consumer summary digest was unchanged;
its catalog entry was absent and its existing lock was retained. That observation
preceded the consumer-owned catalog closure recorded below.

The subsequent two-file documentation delivery is established only by the
guarded helper's exact commit/tree, clean-commit gate and confirmed remote result in
`D:/Compact_Evidence/candle/runs/lfm3-catalog-recheck-publish-20261029-ea026436/publication.json`.
It preserves the reviewed consumer observation without another live consumer
check, new supplier implementation or model/package/deployment operation.

Catalog closure is verified at Candle `969beab2`: the consumer catalog contains
exactly one relative `runs/portable-cpu-20261029` entry resolving to the retained
canonical receipt. Ownership was resolved from completed historical catalog
commands and an exclusive old-file handle; the task lock is released. The 12
prior entries and retention flags were preserved. Only receipt catalog metadata
changed; published consumer `303dfa10`, Candle `6a46737c`, qualification fields,
package bytes and owner TODO edits remain unchanged. [HISTORY](HISTORY.md)
records the exact receipt/catalog digests and ownership evidence.

No Candle implementation or catalog task remains in this audio slice.
[TODO](TODO.md) identifies the next consumer-owned read-only voice gap/source
matrix and model-free preflight plan, subject to its voice-specific owner return.
Existing Edge/MOSS qualification remains open. This reconciliation selects no
consumer execution or publication; prior native and software results remain
retained source-bound proof, not new runs.

The separately authorized five-file documentation publication is established
only by the guarded helper's exact commit/tree, clean-commit gate and confirmed
remote result in
`D:/Compact_Evidence/candle/runs/lfm3-catalog-closure-publish-20261029-969beab2/publication.json`.
It saves the closure and conditional planning handoff without changing frozen
inputs, consumer pins or any model/package/deployment state.

Status: Complete with verified limitations for finite native CPU-F32 TTS/ASR.
The LFM3 backbone, released audio encoder, codebook embeddings, three-pass
MaskGIT depth decoder and LiquidCodec synthesis are implemented with Candle
operations. Existing LFM2 APIs/defaults and consumer revisions are preserved.

The pre-review native candidate produced 66 nonterminal code frames and
126,720 mono 24 kHz samples (5.28 seconds), ending at audio EOS. Its final replay
returned identical codes
and the same PCM16 WAV SHA-256:
`742f55e94551895119741b410a0fc82a34ebe68298aaf143bd889bb25221016e`.
Seven-frame codec chunks plus final overlap flush differed from full synthesis
by at most `2.4400651e-6` F32 PCM (local limit `1e-4`), with equal lengths and
terminal finalization. Peak amplitude was 0.6436264, with no saturated samples.

Native ASR ended at text EOS on both the independent native reference WAV and
Candle's own WAV. The Candle round trip transcribed:
"Hello, this is Symbio Voice testing local audio without Python."
This is finite synthetic-speech proof, not a speech-quality or ASR benchmark.

The October 28 review/cleanup model-free gate passed 199 library tests, with six
ignored, and all four example tests. The four CPU libraries and new example checked
locked/offline; strict Clippy, formatting, whitespace, Summary Bank, six-overlay
ownership and the unchanged LFM2 manifest passed. Twelve isolated overlay
controls were retained from the prior candidate; their verifier source is
unchanged and those controls were not rerun.
Independent analytic RoPE, Hann/Slaney, inverse-DFT/overlap and mixed-radix
controls supplement source inspection; no Python oracle ran.

Pinned official native assets are retained once under
`D:/Models/LiquidAI/LFM3-Audio-2B/9d49701c372d6011d900f6abb40c6b296fb706dd/`.
The asset manifest binds 4,169,809,496 bytes including weights, tokenizer,
configs, template and license. All three downloaded asset hashes matched the
official file inventory. All twelve released depth output tables were checked
byte-for-byte equal to their tied input embedding tables.

Exact commands, source/binary identities, input hashes, native Job records,
WAVs and results are retained under
`D:/Compact_Evidence/candle/runs/lfm3-audio-20261028-87e13046/`.
[HISTORY](HISTORY.md) records this completed slice; [TODO](TODO.md) names the
next bounded consumer handoff. [The example](../../candle-examples/examples/lfm3-audio/README.md)
documents usable APIs and commands. No further Candle implementation is
automatically selected by consumer work remaining. Read-only consumer source
inspection supersedes the old adapter proposal: SymbioVoice already implements
it and retains Candle `6a46737c`. Its owner records local TTS/app acceptance;
portable recipient qualification remains consumer-owned. During review of
documentation commit `7630e31b`, the consumer reported local portable CPU
qualification and retained bundle/native artifacts, but its documented top-level
summary and portable catalog entry were unavailable. That review did not admit
that claim.

Review of `2e96f6e3` found the canonical consumer summary at
`D:/Compact_Evidence/symbio-voice/runs/portable-cpu-20261029/summary.json`.
All 18 published-file hashes match consumer commit
`303dfa1073771069c13528aeea2b6171ce894ed7`; all 69 bundle build-input hashes
match its current source. ZIP, manifest, executable and six DLL hashes match
the retained receipt. A newer owner edit to its TODO is separate from that
published identity. These checks verify the binding of the recorded Windows
x64 CPU proof; no model, browser or recipient test was rerun. Manifest, lock and
runtime evidence retain Candle `6a46737c`. Catalog registration alone was pending
behind an existing `.index.lock`, which that review left untouched. The later
consumer-owned registration closes that historical traceability gap. The
consumer's own TODO remains authoritative for live status, without automatic
repin or another Candle implementation task. Clean OS VM, other Windows builds,
GPU, installer/public release and Edge/MOSS qualification remain separate.

Read-only review/recheck first matched all 30 candidate files, the native
executable and compact proof archive to that prior receipt. Earlier model-level
history-window, checked-dimension and stream-finalization findings were closed.
Cleanup then fixed three newly demonstrated control defects: top-k cutoff ties
remain eligible, direct sampler calls respect their repetition window, and
`--verify-codec-chunks` conflicts with ASR and inspection. Regression tests
failed before the fixes and passed afterwards. Historical publication wording
was corrected without reopening D1 or changing the consumer pins.

The current cleanup receipt is
`D:/Compact_Evidence/candle/runs/lfm3-review-cleanup-20261028-87e13046/summary.json`.
It binds the reviewed working-tree bytes and current model-free commands.
No real-model run or release executable rebuild ran in this cleanup pass.
Earlier native WAV/ASR results qualify their original candidate only; consumer
adoption needs a fresh receipt for the source it actually selects.

The October 28 Closeout/Publish saved the reviewed source and records
on Candle `main` through `.tools/gitpush.ps1`. Its exact delivery commit/tree,
fresh clean-commit gate and confirmed remote result belong to
`D:/Compact_Evidence/candle/runs/lfm3-audio-publish-20261028-87e13046/publication.json`.
Only that receipt establishes publication. The gate includes model-free Python
module-layout and typed-receipt checks; no Python model runtime is introduced.

The October 29 review kept the prior sampling and codec-admission findings
closed, then reproduced a newly found WAV defect: an odd-sized terminal chunk
could omit its pad byte while satisfying the declared RIFF length. The parser
now rejects that truncated extent. Properly padded metadata before and after
the data chunk preserves exact PCM. All five example tests, four CPU-library
checks, the example check, strict example Clippy and formatting passed in this
pass. Current proof and documentation-verifier results are retained in
`D:/Compact_Evidence/candle/runs/lfm3-wav-review-20261029-6a46737c/summary.json`.
That review retained the prior 609-test publication gate without rerunning it,
and performed no model run or publication.

The separate WAV-repair Closeout/Publish used `.tools/gitpush.ps1` to save only
the seven reviewed files at `a213f04f`. Its clean-commit software gate, exact commit/tree
and confirmed remote result belong to
`D:/Compact_Evidence/candle/runs/lfm3-wav-publish-20261029-6a46737c/publication.json`.
That receipt confirms 609 Rust tests passed, 14 ignored, five audio example
tests and 197 release assertions on each PowerShell host. These are retained
results, not new tests run by this recheck. They do not renew native model
qualification or change consumer acceptance.

All six model Jobs used four CPU threads, context 1024, an 8 GiB Job memory
ceiling and a 180-second wall limit. Every child exited 0 and was absent after
cleanup. Peak Job memory was at most 7,609,962,496 bytes; peak working set was
11,146,944,512 bytes including read-only file mappings. The Job limit is not an
8 GiB resident-memory guarantee. Final physical/commit headroom was
46,844,669,952 / 42,444,251,136 bytes. The final rebuilt binary replayed the
same TTS codes/WAV and ASR token IDs after malformed-dimension guards were added.
The operator explicitly allowed existing foreign Python processes to remain
("continue, we have plenty of mem"); fresh admission enforced all other checks.
The two foreign processes were preserved; the native implementation and review
tasks executed no Python.

Verified limits: one sequence/clip, CPU F32, default RoPE and the released
safetensors namespace. GPU, lower precision, native GGUF, full reference-model
tensor parity, broad language/quality evaluation, live input frontend/encoder,
interleaved conversation, tools and product deployment are unqualified here.

This documentation reconciliation changes no model/runtime behavior, package,
installation, activation or consumer pin/default. Native model qualification
and full portable-recipient acceptance retain their existing limits.
The old disk cleanup batch remains unapproved and untouched.

---
AI-edited: 2026-10-29 | agent=Codex/root | task=lfm3-catalog-closure-publish | change=bind the documentation delivery separately from consumer acceptance
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-mixed-runtime-publish | change=save the scoped packed CPU, evidence and parity handoff
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-sensitivity-replay-admission | change=record the new preflight and its verification boundary
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-w3-cpu-parity | change=record the completed Windows CPU parity and process release
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-proof-reseal | change=record the corrected oracle and stronger replay verification
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-cap-admission | change=record qualified lower-cap single-w3 CPU proof
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-handoff | change=record the verified CPU baseline for the held device comparison
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-device-loader | change=record local device routing without extending runtime qualification
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=record verified bundle bytes and the remaining CPU run
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-bundle-run-proof | change=record bound inputs and the current host admission blocker
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-gguf-baseline | change=record the real package and the remaining native gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-package-review | change=record the repaired package checks and unchanged readback
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-native-gguf-admission | change=record verified Windows admission and the separate inference gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cpu-trace | change=record the bound trace and native routing control
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-host-counter-verification | change=close the resource receipt validation finding
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-frozen-trace-order | change=record admission and raw-first refusal controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-admission-recheck | change=record blocked preflight regression and stock launch controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-runner-lifecycle | change=record late refusal cleanup and terminal Job evidence
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-acceptance | change=record the verified offline acceptance boundary
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-preflight-freshness | change=record the preflight timing controls and suite result
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-raw-7g | change=record the lower-cap binding and stock refusal
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-verified-workers | change=record exact Windows raw CPU parity and process cleanup
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-raw-parity | change=record exact GGUF-to-raw Windows CPU parity and cleanup
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cuda | change=record the compiled GGUF CUDA path and outstanding host admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-recheck | change=record the native preflight regression and preserved binary binding
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-stop-evidence | change=record model-free VRAM stop and diagnostic retention
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-native-admission | change=record manifest acceptance and clean release on the CUDA executable
