# LFM3-Audio completion history

## Single-w3 warmed CUDA allocation control at 8 GiB

The RTX 4090 control held the checked GGUF's 286 zero-filled allocations
together after warming cuBLAS and cuRAND. The loaded CUDA DLLs matched the
selected paths and hashes. Peak Windows Job commit was 7,836,491,776 bytes
under the 8 GiB cap. Sampled device-wide VRAM peaked at 7.74 GiB under the
16 GiB ceiling. Nine GenAce workers passed fresh verification. The child
and launcher both exited `0`, and the Job released. The separate full-model
CUDA comparison and its actual memory measurements remain in the
[LFM3 queue](TODO.md#lfm3-single-w3-follow-ups).
[8 GiB capacity receipt](D:/Compact_Evidence/candle/runs/lfm3-gguf-cuda-capacity-8g-prep-20261130/closeout.json).

## Single-w3 synthetic recovery intake verified on Windows

The local fixture produced byte-identical packed payloads before and after
checkpoint reload. Candle derived the exact v1 record used by native replay.
The selected projection moved from 1016 to 2032 and the other three outputs
matched. The fixture intake also checked independently supplied paths and
refused an incorrect parent, projection, or reload pair. The synthetic
proof leaves the independent GenUni producer handoff in the owning queue.
[Exchange proof](D:/Compact_Evidence/candle/runs/lfm3-scale-exchange-20261130/closeout.json) ·
[Intake proof](D:/Compact_Evidence/candle/runs/lfm3-scale-exchange-intake-20261130/closeout.json).

## Single-w3 GGUF scale derivative passed synthetic Windows proof

The versioned JSON record binds the parent manifest and the digest of the
resulting packed projection. Its sorted edits supply only new FP16 scale bits.
The model-free fixtures preserved trit bytes and the 112-byte synthetic
PTQ1_0 allocation. The selected CPU output doubled from 1016 to 2032. The
unmodified block still produced 1016. The refusal suite checked wrong parent
and role, altered parent data, duplicate and out-of-range edits, invalid
scales, and a mismatched packed digest.
[Synthetic proof](D:/Compact_Evidence/candle/runs/lfm3-gguf-scale-derivative-20261130/closeout.json).

## GGUF CUDA reproduction through a checkout runner

The portable PowerShell runner verified the sealed plan without launching
inference. Windows fixtures exercised refusal without consuming an attempt,
successful exit, child failure, sampled VRAM stop, and sampler failure. The
existing offline verifier still binds five IDs, 40 logits, reset, packed
placement, storage counts, and process release. The local evidence preserves
the original CUDA, streamed trial, raw CPU, and GGUF CPU wrapper identities.
[Reproduction proof](D:/Compact_Evidence/candle/runs/lfm3-gguf-runner-20261130/closeout.json).

## Frozen LFM3 single-w3 raw and GGUF matched on Windows CPU

The raw bundle and unchanged GGUF matched all five top IDs and 40 selected
logits exactly. Both verified cache reset, one packed PTQ1_0 weight, 285
dense F32 tensors, and a shared embedding/output table. Both Jobs exited
`0` and released under the 7 GiB cap and 2 GiB host reserve with eight
freshly verified GenAce workers admitted for each exact plan.
[Raw CPU parity](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/inference-raw-7g/parity.json) ·
[GGUF CPU parity](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/inference-gguf-7g/parity.json).

## Single-w3 Windows CPU packet and admission history

These checkpoints precede the completed raw and GGUF CPU runs above.
Admission and CUDA holds describe the recorded checkpoint at the time.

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

The [device acceptance verifier](TERNARY.md#verify-an-owned-packed-cuda-run-offline)
now checks the exact planned binary and inputs, the Job log and resources,
and the candidate's placement and reset before accepting numerical parity.
It rejects host and VRAM samples outside the approved interval before the
Job starts. The timing controls passed with the rest of the offline verifier
suite. Packed CUDA runtime parity and independent bundle CPU parity remain
open in the [LFM3 queue](TODO.md#lfm3-single-w3-follow-ups).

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
the executable and source inputs, and the saved Candle trace. The current
Windows suite passed 57 model-free tests. The refreshed stock preflight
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
strict Clippy, six example tests, and 66 Python controls passed. Both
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

## Unchanged LFM3 single-w3 GGUF export, admission, and CPU trace routing

The GGUF package preserved the 285 BF16 tensors, one packed projection, and
the pinned prompt assets. Native Windows admission verified all 286 tensors
and refused the wrong manifest, changed template, and misaligned extent.
The bound CPU trace command also admitted the package before refusing a
deliberately invalid token. The owned Jobs released. The raw-bundle and
GGUF inference comparisons completed later under their separate plans.
[Trace closeout](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/closeout.json).

## Independent LFM3 single-w3 bundle exported and admitted on Windows

The export preserved all 285 retained BF16 tensors and the pinned PTQ1_0
projection in a 3,447,552,116-byte bundle with the prompt assets and tied
table contract. The Windows example read the complete bundle before rejecting
an invalid token and refused a modified template. Both controls released
their Jobs. The frozen inference trace and residency check followed later.
[Export closeout](D:/Compact_Evidence/candle/runs/lfm3-single-w3-real-export-20261130/closeout.json).

## LFM3 packed device comparison gained an offline acceptance verifier

The verifier derives the next case from the sealed CPU trace and checks
the planned CUDA binary and device, owned Job, sampled memory, packed
placement and byte counts, reset, and parity. Model-free controls exercise
the acceptance and refusal paths. The real-oracle fixture also passed when
Python started through an executable symlink.

## Real LFM3 single-w3 loader selects the storage device

The loader places dense F32 weights and the retained PTQ1_0 projection on
the selected device, checks packed placement, and retains the CPU default
and tied table. Windows library and example tests, strict Clippy, and the
CUDA feature compile check passed. The GPU trace and process VRAM remain
separate runtime gates.
[Loader closeout](D:/Compact_Evidence/candle/runs/lfm3-real-device-loader-20261130/closeout.json).

## Resealed LFM3 single-w3 CPU parity passed with lower Job caps

Packet `cb5fe2ae` retained all pinned inputs and passed under 20 GiB for the
teacher and 8 GiB for Candle. Both Jobs exited 0, reproduced their reset
traces, and released their processes. All five top IDs matched and the
peak error across 40 logits was `1.43365e-5`. The first launch check refused
an unverified Python process before model dispatch. The qualified retry
retained two threads, 900 seconds per Job, and 2 GiB host headroom.
[Closeout](D:/Compact_Evidence/candle/runs/lfm3-cb5fe2ae-cpu-20g8g-20261130/closeout.json).

## LFM3 evaluator and sensitivity replay check reference source continuity

The v2 comparison verifies the evaluator files in the Candle checkout used
for the launches. A sensitivity replay verifies the same relative model-code
and Transformers paths and file digests as its completed CPU fit before
loading the teacher. Model-free controls cover refusal of a different launch
directory or reference tree and acceptance of byte-identical copies.

## Generic LFM3 sensitivity replay verifies CPU completion before loading

The owner can seal the finished CPU sensitivity fit after bounded Job
cleanup. The seal binds the report in the Job log, the prior producer and
its inputs, and the nine-projection manifest. The replay checks those
identities and the packed file digests before importing the model runtime.
Model-free tests verify the seal and refuse missing or unsuccessful Jobs,
missing or detached reports, a stale producer, and changed payloads. The
retained single-w3 artifact and historical sensitivity results retain their
original proof.

## LFM3 precision comparisons bind approved Windows Job limits and commands

The v2 comparison manifest requires the approved time, Job memory cap,
working directory, and complete Python argument array for both runs of each
lane. The verifier checks the reference and Q4 subcommands and the retuned
reference command, including its bound development evidence. Model-free tests
exercise all three real CLI parsers and reject mismatched caps, commands,
and incomplete receipts. Historical precision results retain their original
scope. CUDA and the 24 held-out cases remain held.

## LFM3 evaluator terminal acceptance tightened

The chat comparison and recovery verifier now require a resumed Windows Job
and an explicit null launcher error. Model-free tests reject a non-null
error, a missing error field, and a child that never resumed. Both retained
development terminals still verify as process records. Their precision
decisions retain their original evidence and scope.

## LFM3 single-w3 CPU proof repaired and resealed

All 762 Q8_0 half-neighbor checks passed after widening only the rounding
addition. Verify-only refused omission of either executing Python source.
The rebuilt example refused a changed winner outside the probe columns.
The successor verified 3,482 bound files and consumed no real inference.
[Reseal receipt](D:/Compact_Evidence/candle/runs/lfm3-cpu-proof-reseal-20261129/closeout.json).

## LFM3 real-checkpoint single-w3 Windows CPU parity completed

At `b87e9ab0`, the packed teacher and Candle matched five top IDs and 40
selected logits within `1.43365e-5` across prefill and cached decode.
Reset replay matched the teacher's full logits and Candle's selected logits.
The serial 24 GiB teacher and 16 GiB Candle
Jobs exited cleanly. A packet-specific exception admitted only verified
GenAce workers and refused an unrelated live Python process in its control.
The original packet, CUDA hold and sealed 24-case lock were preserved.
[CPU parity receipt](D:/Compact_Evidence/candle/runs/lfm3-real-w3-cpu-parity-20261129-genace/closeout.json).

## LFM3 real-checkpoint CPU loader and oracle ready

The direct source-and-sidecar loader passed the native model-free admission
without allocating model weights. Five altered admissions were refused.
The locked offline example build, 12 LFM3 Rust tests and 36 Python tests
passed. Those checks cover the real-width packed arithmetic and preserve
the synthetic and dense paths. The real-checkpoint CPU packet was frozen
and reverified offline with zero model executions.
[Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-real-loader-oracle-20261129/closeout.json).

## LFM3 real-checkpoint single-w3 admission completed

On base `405076de`, the offline admission tool scanned the whole pinned
LFM3-1.7B shard and hashed the original `w3` from the same open file. It
recorded the retained 512-wide rotation, packed artifact and 286 role
extents. The Windows Python suite passed 31 tests. Model-free regressions
refused a same-size payload substitution, overlapping extents, an altered
dense role and a wrong `w3` shape. The model-free record counts the tied
table once and names the loader and oracle prerequisites for CPU parity.
The original held-out case lock remains sealed.
[Admission receipt](D:/Compact_Evidence/candle/runs/lfm3-real-admission-20261129/admission.json).

## LFM3 mixed bundle and source inventory integrity review

The Windows fixture probe demonstrated that the original loader accepted
two dense roles backed by the same GGUF bytes. The repaired loader rejects
that file before inference. The source inventory now seals the bytes it
uses for shard metadata, and planning detects a replaced shard. The two
synthetic bundles reproduced and retained their native CPU parity.
[Review receipt](D:/Compact_Evidence/candle/runs/lfm3-mixed-review-20261129/closeout.json).

## LFM3 mixed w3 bundle passed Windows CPU qualification

`fixture-w3-v1` exported and reloaded the three-layer synthetic model with
only `w3` packed. It matched all 576 scalar-reference logits within `2.81e-6`,
passed the cache contract, and measured packed and dense weight residency.
Six malformed bundles were refused. The legacy all-packed bundle reproduced
byte-for-byte and passed its Windows CPU comparison.
[Mixed run receipt](D:/Compact_Evidence/candle/runs/lfm3-mixed-bundle-20261129/mixed/summary.json).

## LFM3 raw PTQ1 w3 passed the mixed FFN CPU fixture

The Windows CPU test loaded raw PTQ1 `w3` at 512- and 2,048-wide inputs and
checked dense `w1` and `w2` around it. The separate all-packed FFN and dense
oracle passed in the same 10-test run. This covers synthetic packed execution
and its arithmetic boundary while the mixed bundle remains the next step.
[Native Job receipt](D:/Compact_Evidence/candle/runs/lfm3-packed-fixture-20261129/offline-evidence-packed-dense-regression-final.job.json).

## LFM3 offline comparison evidence gate completed

The offline regrader reconstructed both paired prompt locks and checked 96
prompt answers and 32 recovery answers. Both historical recovery development
Jobs reproduced the refusal. Candidate identity, distinct launcher terminals,
exact prompt lineage, and output preflight now gate subsequent comparisons.
[Offline replay receipt](D:/Compact_Evidence/candle/runs/lfm3-offline-evidence-20261129/evidence.json).

## LFM3 required-key prompt qualified on Windows CPU

The independently authored eight-case qualification passed on the pinned
BF16 reference, retained layer 0 `w3` PTQ1, and official Q4_K_M. The
required-key prompt gained seven exact answers across the three lanes
with no regressions. The matched lock and both Windows Job terminals
bind the adoption decision to the tested profile. The separate 24-case
hold remained in place.
[Qualification receipt](D:/Compact_Evidence/candle/runs/lfm3-prompt-qualification-20261129/summary.json).

## LFM3 prompt contract breadth completed on Windows CPU

The development-only lock reproduced byte-for-byte. BF16, retained PTQ1
and official Q4_K_M ran all eight ordinary and all eight required-key prompts.
The comparison recovered the required fields in all eight previously
incomplete answers and produced seven additional exact answers. Both Jobs
exited 0 and released their processes. The original 24-case hold stayed in
place.
[Breadth evidence](D:/Compact_Evidence/candle/runs/lfm3-prompt-breadth-20261129/summary.json).

## LFM3 required-key prompt control completed on Windows CPU

The pinned required-key variants recovered the missing `unit` field on
BF16, retained PTQ1 and official Q4_K_M. All three retained the correct
negative debit, and their forced sign margins still depended on key order.
The control evaluated the same two development cases and kept the
original 24 held-out cases sealed.
[Prompt control evidence](D:/Compact_Evidence/candle/runs/lfm3-prompt-control-20261129/summary.json).

## LFM3 parsing diagnosis completed on Windows CPU

The BF16 teacher, retained PTQ1 projection and official Q4_K_M all
generated the correct negative debit and omitted `unit` from the duration
answer. Changing JSON key order reversed the forced-choice sign margin
on all three backends with identical choice token IDs. The next control
changes the prompt contract on the development cases.
[Paired CPU evidence](D:/Compact_Evidence/candle/runs/lfm3-parsing-diagnostic-20261129/summary.json).

## LFM3 parsing-aware w3 trial closed at development admission

Two Windows CPU jobs reproduced the retuned PTQ1 file and its development
grades exactly. Both projections scored 7/8. The retune increased mean
parsing choice loss from 1.632059 to 1.637432 while preserving paired exact
answers. The held-out admission refused the new payload and Candle kept
baseline precision. [Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-w3-recovery-20261129/summary.json).

## LFM3 layer 0 w3 precision decision

The 24-case Windows CPU chat comparison reproduced token sequences,
exact grades and choice scores across independent launches. The retained
layer 0 `w3` PTQ1_0 tied both baselines at 20/24. Its choice loss was lower
than the BF16 teacher and higher than the official Q4_K_M. The precision
policy stayed at the baseline because the parsing regression survived a
separate check excluding three underspecified response formats. All six
development and held-out Jobs exited 0. [Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/summary.json).

## LFM3-1.7B three-layer FFN sensitivity measured

The CPU pilot compared 512-wide rotations and nine individual PTQ1_0
projections, then combined the projections and replayed the packed artifact
on RTX 4090. The official LiquidAI Q4_K_M ran on both devices through
llama.cpp b11960 at `8642541b`. All quality lanes used the same eight
held-out token sequences. The combined ternary policy scored 4/8 with
mean choice NLL 1.3474, compared with 4/8 and 1.1394 for the teacher and
5/8 and 1.2954 for official Q4_K_M on CPU. Layer 0 `w3` alone scored
6/8 and 0.6795, sufficient to select it for a wider screen.
[Terminal evidence](D:/Compact_Evidence/candle/runs/lfm3-ffn-sensitivity-20261129/summary.json).

## Standalone LFM3-1.7B qualified on Windows CPU and RTX 4090

Packet 1bf5031c verified the full 3,457,635,448-byte checkpoint,
24 draft bindings and 3,457 runtime files. It ran six stages in one
authorized attempt under the fixed numerical criteria. Exact top IDs
matched at all 387 positions per candidate device. All 4,257 selected
logits per device passed; the worst absolute error was
1.0538143615723694e-4 on sliding CPU. Every Job exited with code 0
and released its PID.

The owner authorized a packet-specific admission change after repeated
quiet-host stops. Cargo and rustc appeared in the model-free admission
fixture, and Python was present before the real short reference and
sliding CPU stages. The reference launcher allowed unrelated Python
while preserving its executable mutex and bounded Windows Job. Resource
floors, competing-model exclusion, and cleanup were exercised by the
fixtures and the production audit. The separately granted 30-minute
sliding CPU cap covered its measured 1,257.187-second Job. The total
attempt ran for 1,528.776 seconds. [Terminal audit](D:/Compact_Evidence/candle/runs/lfm3-standalone-resource-gated-20261117/terminal-audit.json).

## Coordinated standalone attempt stopped before RTX 4090

Five active project chats received the quiet-window request. The owner
released the holds before launch and granted exact packet `4fd3ad94`.
After the active build exited, preflight and whole-checkpoint verification
passed. Both short CPU Jobs exited with code 0 and released their PIDs.
The comparison reproduced all 33 top IDs and maximum probe-logit error
`2.1144531249461807e-5` across 363 values.

Cargo PID `25192` started while the attempt was underway. At
`short-cuda0` admission it remained active, while all three resource
floors passed. The controller stopped before GPU dispatch and consumed
the one attempt. Terminal audit (`lfm3-standalone-coordinated-20261117/terminal-audit.json`).

## Reserved-window standalone attempt stopped before RTX 4090

After the active build exited, the owner reserved the host and granted
exact packet `04942f90`. The verifier checked the unchanged six-stage
contract, retained executable and full checkpoint. The short CPU
reference and Candle stages exited cleanly, reproduced all 33 top IDs,
and compared all 363 selected logits within `2.1144531249461807e-5`.
Both Jobs released their processes.

The next census found new Cargo and Python jobs. All three resource
floors still passed. The quiet-host gate stopped before dispatching
`short-cuda0` and preserved both Job receipts and the comparison.
This consumed the packet. Terminal audit (`lfm3-standalone-reserved-20261117/terminal-audit.json`).

## Standalone successor stopped before short Candle CPU

The explicitly authorized `1f7f0537` successor retained the model,
runtime, reference and exact numerical contract under a fresh output
root. The initial census and full checkpoint verification passed.
The short CPU reference exited with code 0, released its PID, and
recorded a peak Job memory of 20,992,458,752 bytes. A later census
found Python PID `32560` before the short Candle CPU launch. The
packet stopped with one stage and zero comparisons, meeting the
stop and cleanup rules. Terminal audit (`lfm3-standalone-fresh-20261117/terminal-audit.json`).

## Standalone production attempt stopped at first RTX 4090 admission

On November 17, 2026, EdgeSymbio cleared and packet `ab4b2858` passed
fresh admission and the full checkpoint hash check. The short CPU
reference and Candle Jobs exited with code 0 and released both PIDs.
Their observed Job memory peaks were 20,990,693,376 and 10,683,109,376
bytes. The 33-token case matched all top IDs and compared 363 finite
F32 logits with maximum absolute error `2.1144531249461807e-5`.

The `short-cuda0` census found Python PID `36636`. Physical memory,
commit headroom and dedicated RTX 4090 memory met the packet floors.
The controller stopped before GPU dispatch and returned exit code 1.
The two short CPU Jobs and one comparison are retained. The attempt is
consumed. Terminal audit (`lfm3-standalone-docs-bound-20261117/terminal-audit.json`).

## Standalone text qualification preparation

These notes record the state before the [completed standalone qualification](STATUS.md#standalone-lfm3-17b-qualification).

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
a 384-token context. The sealed packet fixed the absolute logit tolerance
at `0.001`. The tokenizer exposes 125,033 token IDs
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
identifies the superseded inert packet bound to the clean MoE/LFM3 snapshot.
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

## 2026-10-29: five-record catalog-closure delivery

The paired Closeout/Publish covers only the five reviewed root/audio records.
Intake observed an empty index and refreshed `origin/main` at `969beab2`.
The guarded helper's exact commit/tree, clean-commit software gate, confirmed
remote result and owned-resource disposition are recorded in
`D:/Compact_Evidence/candle/runs/lfm3-catalog-closure-publish-20261029-969beab2/publication.json`.
Only that confirmed receipt establishes publication. This delivery saves the
catalog closure and bounded consumer-owned planning handoff without rechecking
live consumer state. Implementation checkpoint `a213f04f`, consumer Candle
`6a46737c`, frozen inputs and owner edits are preserved. No model run, package
build, installation, activation, consumer dispatch or release/tag is included.

## 2026-10-29: portable receipt catalog closure

At clean Candle `969beab2`, read-only recheck confirms that
`D:/Compact_Evidence/symbio-voice/index.json` contains exactly one relative
`runs/portable-cpu-20261029` entry resolving to its retained `summary.json`.
The catalog SHA-256 is
`422ad4856444c4ddc817a9370d9a6afb7e9ba3e54ea4113c947475f0c9419668`;
the canonical receipt SHA-256 is
`0b5cba89be1a2d1e79950434fe8262e10caac6767d6bb6cdbe7bc33ccf3495a8`.
Its prior `03933cf9` digest remains the historical pre-registration identity.

SymbioVoice resolved ownership using completed creator/writer commands, their
recorded timestamps and an exclusive handle on the old persistent sentinel.
Those commands used `OpenOrCreate/FileShare.None` and disposed their handles
without unlinking the file. This was positive protocol/ownership evidence,
not age-based lock breaking. Registration used an exclusive new task lock and
atomic metadata replacements; that lock is released. All 12 prior catalog
entries/extensions and `safeToRemove=false` were preserved. The receipt's
`catalog.ownershipDisposition` retains the exact command identities and checks.

Only catalog metadata changed in the receipt. Consumer `303dfa10`, Candle
`6a46737c`, native/source/artifact qualification and package bytes are unchanged;
the existing owner TODO edit was preserved. Candle accepts this traceability
closure without another supplier implementation or qualification packet.
The remaining consumer step is the voice-specific gap/source-matrix review and
model-free preflight plan in its own queue. Edge native and MOSS acceptance stay
open; no new model run, build, install, activation, dispatch or push is selected.

## 2026-10-29: four-record catalog-handoff delivery

The paired Closeout/Publish covers only the four reviewed documentation files.
Intake observed an empty index and refreshed `origin/main` at `2e96f6e3`.
Implementation checkpoint `a213f04f`, consumer Candle `6a46737c`, frozen inputs,
owner edits and existing acceptance limits remain unchanged. Existing Summary
Bank routes cover these records; no route or implementation change is selected.

The guarded helper's exact commit/tree, clean-commit software gate, confirmed
remote result and owned-resource disposition belong to
`D:/Compact_Evidence/candle/runs/lfm3-catalog-docs-publish-20261029-2e96f6e3/publication.json`.
Only its confirmed receipt establishes publication. This delivery preserves
the preceding read-only consumer observation and conditional catalog handoff;
it does not recheck live consumer status, resolve its lock or dispatch work.
No model run, package build, installation, activation, release/tag creation or
old disk cleanup is included.

## 2026-10-29: 2e96f6e3 review and portable receipt recheck

Read-only review observed clean Candle `main` at `2e96f6e3`, equal to its
tracking ref. All four publication-file hashes, the tree and guarded-log digest
match its retained receipt. The diff changes documentation only; implementation,
tests, lock and Summary Bank remain unchanged from `a213f04f`. No new Candle
implementation defect was found. Earlier native/software gates remain retained
source-bound results, not tests rerun here.

The consumer's previously missing canonical summary now exists at
`D:/Compact_Evidence/symbio-voice/runs/portable-cpu-20261029/summary.json`, with
observed SHA-256
`03933cf94028641fabe5144ff762a52761d0ee4e4603890d15aead13874735ed`.
Its 18 published-file hashes match consumer commit
`303dfa1073771069c13528aeea2b6171ce894ed7`. All 69 bundle build-input hashes
match the current consumer files; the ZIP, manifest, executable and six DLLs
also match their recorded hashes. The later owner TODO edit is not part of that
published receipt and is preserved. Manifest, crate and lock retain Candle
`6a46737c`; frozen model inputs remain external to the bundle and untouched.
This verifies the recorded local Windows x64 CPU evidence binding, without new
native/browser/recipient execution or broader platform/release acceptance.

Catalog registration is explicitly pending because the existing `.index.lock`
was retained; `D:/Compact_Evidence/symbio-voice/index.json` still contains no
portable-run entry. We do not infer stale ownership or break that lock. Cleanup
narrows TODO to consumer-owned lock resolution and catalog registration from
existing proof. No repeated preparation, build or native qualification is
selected. Only four Candle records change; no consumer files, pins, artifacts,
Rust source/tests, fetch, commit, push or bulk deletion is included.

Current checks passed: `cargo fmt --all -- --check`,
`scripts/lfm2-vl/verify-summary-bank.ps1` (audio/default below 256 KiB),
`scripts/verify-fork-overlays.sh` (349 paths, six overlays, 35 shared),
`scripts/lfm2-vl/verify-mod-manifest.sh` (215 paths; fixture attributes unchanged)
and `git diff --check`. No Rust tests or compilation were repeated for this
documentation-only delta.

## 2026-10-29: four-record portable-evidence handoff delivery

The paired Closeout/Publish covers only the four reconciled documentation
files. Intake observed an empty index and refreshed `origin/main` at `7630e31b`.
No code, tests, dependencies, frozen inputs, consumer pins or consumer files
are included. Existing Summary Bank routes remain unchanged and are validated.
The guarded helper's clean-commit software gate, exact commit/tree, confirmed
remote result and resource disposition are retained in
`D:/Compact_Evidence/candle/runs/lfm3-evidence-docs-publish-20261029-7630e31b/publication.json`.
Only that receipt establishes publication. This delivery preserves the earlier
consumer observation and conditional evidence-reconciliation handoff; it does
not recheck live consumer artifacts or admit their qualification. No model run,
package build, installation, activation, consumer dispatch, release/tag creation
or old disk cleanup is included. Implementation checkpoint `a213f04f`, consumer
Candle `6a46737c` and all existing native/recipient limits remain separate.

## 2026-10-29: 7630e31b documentation and handoff recheck

Read-only review observed clean `main` at `7630e31b`, matching its tracking ref,
all five publication file hashes, the retained tree and guarded-log digest.
The diff changes records only; implementation, lock and Summary Bank bytes are
unchanged from `a213f04f`. Prior WAV and reconciliation findings remain closed.
No new Candle implementation defect was found. The 609-pass/14-ignored gate
and earlier audio tests remain retained source-bound proof, not new test runs.

The new discrepancy was the follow-up state. Read-only consumer inspection
observed `075439d` with 19 owner-dirty paths and the unchanged Candle `6a46737c`
pin. Its TODO/HISTORY now report local `SV-PKG-001` qualification. The referenced
`D:/Compact_Evidence/symbio-voice/runs/portable-cpu-20261029/summary.json` was not
present, nor was a portable entry in its catalog. The run directory does contain
a ZIP, browser results, `bundle`/`bundle-final` manifests and
`native`/`native-qualified` results. Their existence alone does not bind one
canonical source/artifact/qualification claim; this pass did not admit it.

Cleanup replaces the superseded preparation proposal with consumer-owned,
model-free reconciliation of existing proof, or recognition of a subsequently
finished canonical receipt. Live consumer status stays in its own queue rather
than becoming Candle implementation work. Missing proof is a traceability gap,
not a failed-run verdict or retry allowance. Only four Candle records changed;
no consumer files, pins, frozen inputs, artifacts, Rust source or tests were
modified, and no model/package/deployment, fetch, commit or push operation ran.

Current documentation checks passed: `scripts/lfm2-vl/verify-summary-bank.ps1`
(audio/default routes below 256 KiB), `scripts/verify-fork-overlays.sh`
(349 paths, six overlays, 35 shared), `scripts/lfm2-vl/verify-mod-manifest.sh`
(215 paths; fixture attributes unchanged) and `git diff --check`.

## 2026-10-29: five-record documentation delivery

The paired Closeout/Publish covers only the five reconciled STATUS/TODO/HISTORY
records. Intake observed an empty index, the exact five-file diff and refreshed
`origin/main` at `a213f04f`. No implementation, test, dependency, consumer or
frozen-input file is part of this commit. Existing Summary Bank routes remain
unchanged and are validated. The guarded helper owns the clean-commit software
gate and exact fast-forward delivery; its confirmed commit/tree, commands,
results and resource disposition are retained in
`D:/Compact_Evidence/candle/runs/lfm3-handoff-docs-publish-20261029-a213f04f/publication.json`.
Only that receipt establishes publication. The implementation checkpoint remains
`a213f04f`; consumer Candle `6a46737c` and its owner-held acceptance remain
separate. No model run, package build, installation, activation, consumer repin,
release/tag creation or old disk cleanup is included. The next proposal remains
model-free `SV-PKG-001` preparation, not consumer dispatch or package acceptance.

## 2026-10-29: a213f04f recheck and consumer handoff reconciliation

Read-only review/recheck observed clean Candle `main` at `a213f04f`, matching
its tracking ref and all seven hashes in the retained WAV publication receipt.
The padding-extent finding is verified closed; the changed parser/test diff and
adjacent admission path revealed no new code regression. The prior 609-test
gate and five audio tests are reused by source identity, not claimed as new runs.

The actionable finding was stale coordination: Candle still proposed creating
an adapter that already exists. Read-only SymbioVoice inspection observed HEAD
`075439debdf8f9fb5b46c0e55d6eec84f5652966` with 15 owner-modified paths. Its
`engines/symbio-voice-lfm3/src/inference.rs` implements `VoiceEngine` with native
Candle model/codec operations, and its crate/lock retain Candle `6a46737c`.
`docs/engines/LFM3_AUDIO.md`, `docs/TODO.md` and the retained
`D:/Compact_Evidence/symbio-voice/runs/lfm3-app-6a46737c-20261028/summary.json`
record local app/listening acceptance. That is owner-held historical evidence;
this pass neither reran it nor qualified the later admission edits or a package.

Cleanup corrects current publication wording and marks the adapter proposal
superseded. TODO's next bounded proposal is model-free layout/manifest
preparation for consumer-owned `SV-PKG-001`; its full build/native/recipient
Done When stays unchanged and unproven. No consumer files, pins, frozen inputs,
source code or tests were changed. No model/package/deployment operation,
fetch, commit or push ran. Existing Summary Bank routes cover the record edits;
documentation checks are reported with this pass without another proof bundle.

Current checks passed: `scripts/lfm2-vl/verify-summary-bank.ps1` (audio 20 files
and default eight files, both below the 256 KiB ceiling),
`scripts/verify-fork-overlays.sh` (349 paths, six overlays, 35 shared),
`scripts/lfm2-vl/verify-mod-manifest.sh` (215 paths; 19 text/six binary fixture
attributes) and `git diff --check`. No Rust or consumer test was rerun.

## 2026-10-29: scoped WAV repair closeout and publication

The paired request selects only the verified seven-file WAV-padding repair:
one ASR parser/test file, its example README, and five current-state/history
records. All seven files matched the passing review receipt at intake; the
index was empty and refreshed `origin/main` matched baseline `6a46737c`.
Delivery wording was then updated within those same paths. Existing Summary
Bank routes cover the complete batch and require no route rewrite.

The repair retains its malformed-input rejection and exact valid-PCM controls.
The guarded helper owns the fresh clean-commit software gate and one exact
fast-forward push. Its command/results, candidate identities, confirmed remote
commit/tree and resource disposition belong to
`D:/Compact_Evidence/candle/runs/lfm3-wav-publish-20261029-6a46737c/publication.json`.
Only that receipt establishes publication. Earlier native WAV/ASR receipts
remain bound to their original candidate. No model run, package build,
installation, activation, consumer repin, release/tag creation or old disk
cleanup is included; frozen inputs and consumer pins remain preserved.

## 2026-10-29: published-source recheck and WAV extent cleanup

Read-only review/recheck observed clean local `main` and its tracking ref at
`6a46737ca4e427c00aa704ae30c91d49b91bb238`; all 30 files matched the retained
publication receipt. The prior cutoff-tie, direct history-window and CLI
codec-verification findings remained closed. Coverage reused the unchanged
published model graph/proof and directly inspected the audio group's public
sampling, CLI, WAV admission, tests and records. Those phases regenerated no
context pack and performed no fetch or model run.

One new defect was selected: the WAV chunk loop advanced past the declared
RIFF extent for an odd-sized final metadata chunk without checking for its
required padding byte. [Microsoft's RIFF contract](https://learn.microsoft.com/en-us/windows/win32/xaudio2/resource-interchange-file-format--riff-)
requires word-aligned chunk storage, with padding excluded from the child
chunk's declared size. A regression control failed before the repair even
when the truncated packet's RIFF length matched its actual bytes.

The local repair adds an extent check after padding arithmetic. Positive
controls place padded metadata both before and after data, preserving exact
stereo-to-mono PCM; omitted padding is rejected. The existing fixture builder
is shared by the two WAV tests. No new dependency or inference behavior was
introduced. Current Windows/MSVC, locked/offline proof passed all five example
tests, checks for four CPU libraries and the example, strict example Clippy,
and `cargo fmt --all -- --check`. Retained library/native results are not
represented as new runs. Stale publication-selection wording was updated to
distinguish published `6a46737c` from the local parser patch.

Exact commands, failing/passing controls, source identities and documentation
checks are retained under
`D:/Compact_Evidence/candle/runs/lfm3-wav-review-20261029-6a46737c/summary.json`.
TODO has no additional automatic Candle implementation batch; the proposed
consumer adapter still needs explicit selection and its own current-source
proof. Native runs, package operations, installation, activation and publication
remain held. D1, frozen model/package inputs, consumer pins, owner files and
the old unapproved disk-deletion plan are unchanged.

## 2026-10-28: scoped source closeout and publication

The paired Closeout/Publish selects the 30-file reviewed native audio batch
for Candle `main`: reusable LFM3/audio/codec operations, finite TTS/ASR example,
the private LFM2 encoder-body reuse, existing RustFFT dependency edge, ownership
and Summary Bank routes, and the three reviewed sampler/CLI control repairs.
All candidate hashes matched the review receipt before documentation was updated
for this delivery. There were no staged owner edits or unrelated outgoing
commits; refreshed `origin/main` matched starting baseline `87e13046`.

The existing model-free controls and limited native TTS/ASR proof retain their
exact source identities. This publication introduces no new model execution,
release executable rebuild, model conversion, package build, installation,
activation, consumer repin or release asset. The clean-commit guarded gate adds
the repository's local software checks, including model-free Python layout
and receipt controls; the audio implementation remains native Rust/Candle.

Exact staged paths, candidate identities, command/results, resource disposition
and the guarded helper's confirmed remote result are retained in
`D:/Compact_Evidence/candle/runs/lfm3-audio-publish-20261028-87e13046/`.
Its `publication.json` alone establishes the final delivery commit/tree and
remote confirmation. Broader model parity and consumer usefulness remain
unqualified; source publication does not change their acceptance conditions.
The completed D1 milestone, frozen inputs, consumer pins and earlier immutable
proof remain preserved. The old disk-deletion batch is not part of this save.

## 2026-10-28: review, recheck and control cleanup

The read-only phases compared the 30-file local candidate at main baseline
`87e1304638344bb4644d35ab20284824fa826c77` with the previous source-bound
receipt. All hashes, the qualified executable and software archive matched.
Summary Bank's audio group was read directly, including implementation,
CLI consumers, tests and current records; no saved context pack was generated.
The prior model-frame history bound, dimension overflow guards and codec
finalization findings were verified closed. Full reference-model tensor parity
remains unqualified, as already documented; it was not selected by this pass.

Three new defects were repaired after reproducing them with failing tests:

- Top-k truncated to exactly k indices, excluding tied scores at its cutoff.
  Filtering now retains every cutoff tie, following the official warper
  contract recorded in [SOURCES](SOURCES.md). Greedy tie ordering and fixed-seed
  replay remain covered.
- The direct public sampler applied all supplied history despite its configured
  window. It now trims before validation/penalty; zero disables history, stale
  out-of-vocabulary entries outside the window are ignored, and active invalid
  entries still fail. The model's existing per-frame bound remains in place.
- ASR and inspection accepted `--verify-codec-chunks` without running that
  check. Clap now rejects both combinations before reading files or weights;
  ordinary TTS verification, ASR and inspection remain admitted.

Stale current-tense D1 publication instructions were made historical. The
completed D1 milestone, model inputs, locks, consumer pins, immutable evidence
and owner files were preserved. No cleanup deletion, foreign-process stop,
real-model run, package operation, installation, activation, commit or push ran.

Current native Windows/MSVC Rust 1.97.1 verification used locked/offline Cargo,
two jobs, incremental compilation disabled and the existing owned TEMP/TMP:

- Six focused audio tests passed after two new sampling tests failed before
  repair. The full transformer library suite passed 199 tests, six ignored.
- Four example tests passed after the new codec-admission test failed before
  repair. The tests cover actual clap parsing without model or filesystem use.
- Four CPU-library checks, the example check, strict Clippy and
  `cargo fmt --all -- --check` passed.
- Summary Bank, six-overlay ownership (349 paths, 35 shared), the unchanged
  LFM2 manifest (215 paths) and whitespace checks passed. The twelve prior
  isolated overlay controls were not rerun; their source remains unchanged.

Exact commands, red/green logs, final source identities and documentation
verification are retained in
`D:/Compact_Evidence/candle/runs/lfm3-review-cleanup-20261028-87e13046/summary.json`.
The previous six native Jobs and WAV/ASR results below remain bound to their
original candidate; this model-free cleanup does not renew runtime qualification.
TODO retains only the proposed consumer-owned adapter step, not another
automatic Candle implementation or model attempt.

## 2026-10-28: finite native CPU-F32 TTS and ASR

The selected work implemented the pinned released model directly with
Rust/Candle, from main baseline `87e1304638344bb4644d35ab20284824fa826c77`.
No commit or publication was requested. D1 and immutable consumer packages
remain closed/frozen.

Completed criteria:

- LFM3 width-seven gated convolution, full/sliding attention, per-head output
  gates, sandwich norms and zero-tail partial rotary frequencies.
- Bounded append-only language caches, reset/limit rejection, chunk/full and
  causal/bidirectional controls, with transactional failure handling.
- Shared speech input embedding table, independent tied depth heads,
  bidirectional codebook slots, configured three-pass MaskGIT sampling,
  bounded per-codebook repetition history and natural audio-EOS handling.
- LiquidCodec inverse FSQ, native decoder LFM, exact integer frame repetition,
  F32 inverse FFT and joint audio/envelope overlap-add, including bounded
  transactional streaming state and terminal empty-chunk finalization.
- Exact configured 16 kHz Hann/Slaney log-mel frontend, released three-stage
  downsampler, private feature-only LFM2 body with windowed causal attention,
  exact audio-placeholder embedding replacement and finite greedy ASR.
- Explicit local assets, before/after hashes, official TTS/ASR task templates,
  fresh output/report paths, finite CLI controls and source-bound receipts.

### Native results

Evidence: `D:/Compact_Evidence/candle/runs/lfm3-audio-20261028-87e13046/`.
The final executable SHA-256 is
`c16b9e83864fb0151964b389bd448ce4004171f496c425a3f48f3170f2143836`.
`runtime-source-closeout.json` binds its uncommitted source files and dependency
inputs. Job records retain exact child arguments, limits, times, hashes and
cleanup results.

| Proof | Observed result |
| --- | --- |
| First TTS | 66 frames, 126,720 mono 24 kHz samples, audio EOS, 26,275 ms Job, exit 0 |
| Seeded TTS replay | Identical codes and PCM16 WAV, 27,171 ms Job, exit 0 |
| Codec full/chunk replay | Equal 126,720 samples; max absolute F32 PCM delta `2.4400651e-6`, below preselected local `1e-4`; no final tail/reuse |
| Independent reference ASR | 76,800 input samples at 16 kHz; 479 mel frames/60 encoder tokens; text EOS, 13,972 ms Job, exit 0 |
| Candle round-trip ASR | 84,480 input samples at 16 kHz; 527 mel frames/66 encoder tokens; text EOS, 13,204 ms Job, exit 0 |
| Final guarded-binary TTS | Identical codes/WAV and codec chunk delta; audio EOS, 25,072 ms Job, exit 0 |
| Final guarded-binary ASR | Identical transcript/generated IDs; text EOS, 11,079 ms Job, exit 0 |

The TTS prompt was "Hello. This is SymbioVoice testing local audio without
Python." with American English/female, seed 42, Rust StdRng, audio temperature
1/top-k 128/repetition penalty 1.1 and a 4096-frame history window.
All model Jobs used four CPU threads, context 1024, at most 100 audio frames
or 128 ASR text tokens, an 8 GiB Job ceiling and 180-second wall bound.
All six exited normally and their PIDs were absent after cleanup. Peak Job
memory was at most 7,609,962,496 bytes; peak working set including read-only
model mappings reached 11,146,944,512 bytes. Healthy final physical and commit
headroom was 46,844,669,952 and 42,444,251,136 bytes respectively.

The independent reference transcript was "Hello, this is Simbeo voice testing
local audio without Python." Candle's own waveform transcribed as "Hello,
this is Symbio Voice testing local audio without Python." These are synthetic
short checks, not listening acceptance or independent speech-quality/accuracy
benchmarks. Different precision/seed/runtime outputs are not bit-exact targets.

The source-bound model files and tokenizer were downloaded once, with their
published hashes verified. Every consumed input was rehashed after inference.
Native FFmpeg explicitly resampled the two retained 24 kHz WAVs to 16 kHz;
`resample.json` binds its runtime and each input/output hash. No model conversion
or Python execution occurred. The operator's explicit Python-process override
is recorded; other admission checks remained enforced and both foreign PIDs
were untouched.

### Local software proof

All commands used native Windows/MSVC Rust 1.97.1, locked/offline Cargo,
two build jobs and `CARGO_INCREMENTAL=0`.

- `cargo test --locked --offline -p candle-transformers --lib`: 197 passed,
  six ignored. The initial broader run had 196 pass/one failure due to sandbox
  temp access in an unchanged GPT safetensor fixture. Routing TEMP/TMP to an
  owned workspace scratch directory passed the full suite without source repair.
- `cargo test --locked --offline -p candle-examples --example lfm3-audio`:
  three passed, including template and malformed/rate/extent/channel controls.
- Four-library locked/offline check and new-example check passed.
- Strict Clippy on the transformer library and new example passed.
- `cargo fmt --all -- --check`, explicit rustfmt checks for the two changed
  include files, and `git diff --check` passed.
- Summary Bank passed; the audio group remains below 256 KiB. The union overlay
  gate and twelve isolated-repository controls passed; the unchanged LFM2
  allowlist remained 215 paths (20 fork-origin/195 additions), with 19 text and
  six binary fixture attribute checks.

Independent controls compare partial RoPE against scalar frequencies,
Hann/Slaney energy against an analytic one-bin spectrum, inverse FFT against a
direct inverse DFT, FSQ against mixed-radix values, and cache/codec chunking
against full execution. Read-only independent source comparison found no
numerical or stream-finalization mismatch in the inspected graph.
Final review also added checked tensor-byte products and rejection controls
for malformed convolution/codec dimensions. The rebuilt binary repeated the
same native TTS/WAV and ASR IDs. Three actual CLI rejection controls refused
zero frame allowance, wrong-rate ASR input and an existing output path before
loading weights; no new output/report was created and the old WAV was unchanged.
No Python release/oracle gate, WSL lane, GPU run, consumer package test or
publication ran. See STATUS for the exact qualification boundary.

---
AI-edited: 2026-10-29 | agent=Codex/root | task=lfm3-catalog-closure-publish | change=bind the scoped closure delivery without extending consumer qualification
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-mixed-runtime-publish | change=save the scoped packed CPU, evidence and parity handoff
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-evaluator-launch-bindings | change=record model-free comparison command and Job-limit verification
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-sensitivity-replay-admission | change=record the CPU completion seal and model-free replay refusal proof
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-w3-cpu-parity | change=record the frozen checkpoint parity and verified-worker admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-proof-reseal | change=record verification of the successor without real inference
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-review-source-bindings | change=record checkout and reference-tree identity checks
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-cap-admission | change=record the completed resealed CPU parity and retained admission refusal
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-device-loader | change=record the tested source change and separate CUDA runtime gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=record the verified export and native admission controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-publication | change=record GGUF conversion and model-free native proof
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-reproduction | change=retain the former pending chronology and the portable runner evidence
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-scale-derivative | change=record the verified scale-only acceptance boundary
