# Qwen4-35B-A3B status

## Current boundary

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
BF16 CPU for both `5+1` and `3+2+1`. The bounded Windows CPU prompt example is qualified in BF16 and with one
persisted layer-39 Q8_0 shared-down projection. Full GGUF loading, wider CPU
profiles and CUDA remain open.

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
Job memory. Floating-point payload verification and execution remain open.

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
rows. Released BF16 payloads and any Linux replay remain unverified.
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
authenticated 77 layer-39 ranges from shards 31–33. The [serial CPU executor](TODO.md#q4-4-released-checkpoint-and-cpugpu-profiles)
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
arithmetic path. The six-token diagnostic packs the shared weights from authenticated BF16
weights on every forward. Prompt generation can instead load the pinned
persisted layer-39 weight described below.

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

The `qwen4` example runs one text prompt with the pinned publisher template
and thinking disabled. The profile allows up to 32 positions across the
encoded prompt and requested answer. The chat template counts toward this
limit. Prefill uses chunks of at most five tokens. Greedy decode stops on
the configured budget or on token 248046 (`<|im_end|>`) or 248044
(`<|endoftext|>`). EOS is reported separately from the decoded answer.
The existing six-token numerical diagnostic remains a separate profile.

Set `$inputs` to the pinned intake directory, `$vocab` to the pinned
`tiktoken.model`, and `$shards` to the directory with all 33 pinned shards.
Run from the Candle checkout.

```powershell
cargo run --release --locked --offline -p candle-examples --example qwen4 -- --inputs $inputs --vocab $vocab --shards $shards --prompt "Say OK." --max-new-tokens 5 --verify-reset
```

The example emits JSON with the answer, token IDs, stop reason, stage
timings, and the SHA-256 of each next-token logit row. With `--verify-reset`,
it runs the same request again after resetting the same session and checks
exact logits and answer equality. Oversized requests fail before shard
authentication.

The native Windows BF16 run used a 26-token encoded
prompt and returned `OK.` before EOS 248046. Reset reproduced
all 3 decision rows and the answer exactly. The publisher
tokenizer decoded the same returned IDs to the same text. A 31-token
prompt with one requested token filled the bound. The same prompt with
two requested tokens failed before shard authentication. Peak Job memory
was 3.05 GiB under 5 GiB with verified cleanup. In the short measured
run, shard authentication took 48.6 s
and prefill took 101.2 s. These timings are for the
locally measured BF16 CPU profile.
[Generation receipt](D:/Compact_Evidence/candle/runs/qwen4-prompt-cpu-20261205/closeout.json).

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
prompt path. CUDA and wider packed profiles remain held.
[Windows proof](D:/Compact_Evidence/candle/runs/qwen4-persisted-shared-down-20261205/closeout.json).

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
caches intact. The full released GGUF model and CUDA remain open.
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
output bit-for-bit. Whole-model GGUF inference remains open.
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

The first qualified CPU prefix ran four decoder blocks of the pinned
Qwen4-Exp Q4_K_M split. Layer 3 admits 36,115,456 bytes across 13 projection and norm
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

The local candidate based on `0c18525e` extends the pinned Q4_K_M prefix
through three more recurrent blocks and the second indexed-attention
block. The replay verified 87 weight spans from the authenticated split
under a 5 GiB Windows CPU Job cap.

On `6`, `5+1` and `3+2+1`, all four attention and MoE residuals, the
ordered expert IDs, and their weights matched pinned ggml. Captured
residuals matched byte-for-byte. Both QSA layers admitted the expected
causal rows, and the examined recurrent, KV, pooled-index and raw-tail
caches replayed bit-for-bit after reset. A layer-7 expert-budget refusal
preserved earlier caches and the exact following singleton output.

The first mismatch on shared layer-4 inputs was the BF16 alpha/beta
projection. The GGUF recurrence now follows ggml's packed BF16 dot,
fused ShortConv tap fold, RMS reduction and F32 state update. At layer 7,
the main attention uses ggml's fused IMRoPE and masked F32 reductions
before the packed Q8_0 output. Whole-model logits and CUDA qualification
remain open.
[Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205/verification.json).

### GGUF CPU attention precision

Separate FP32 RoPE products and padded attention reduction restore exact
layer-27 Q/K, context and output on the first 15 tokens. The local full
decoder with the PLE repair matches all 248,320 final logits at 30 tokens
(top ID 550), the six-token control and exact reset under 5 GiB.
[Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-long-prompt-parity-20261205/qsa-fix/verification.json).

## Reproduction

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
AI-edited: 2026-12-05T22:03:48-05:00 | agent=Codex/root | task=docs | change=record Qwen4 GGUF attention parity scope
