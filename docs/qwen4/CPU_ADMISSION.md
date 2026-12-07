# Qwen4 GSQ-RCO Windows CPU admission

The pinned publisher split contains 882 text tensors and 30 optional MTP
tensors. Its [inventory and standalone packed CPU proofs](STATUS.md#gsq-rco-iq3_xxs-split-inventory)
support this admission plan. All seven IQ codecs used by the artifact
have Windows CPU packed parity. The [tiny routed split](STATUS.md#remaining-routed-iq-codecs-on-windows-cpu)
covers typed gate, up and down reads. `gguf_text::Model::open_gsq_rco`
passed the pinned [Windows CPU qualification](#bounded-windows-cpu-qualification).
The existing Q4_K_M Windows CPU profile keeps its own qualification.

## File identity and split validation

Use [ISTA-DASLab revision `0742705378427bf2655f4cfbbfa4cc1a03d37a97`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/0742705378427bf2655f4cfbbfa4cc1a03d37a97).

| File | Bytes | Publisher SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |

Reuse [split authentication](../../candle-transformers/src/models/qwen4/gguf_split.rs).
Open both regular files read-only, check length, stream SHA-256 using the
existing 1 MiB buffer, then parse and read through the same handles. On
Windows allow sharing for read and rename/delete and refuse write sharing.
Validate ordinals 0 and 1, split count 2, total 912, architecture, globally
unique names and exact role, dtype and geometry. Check offsets and spans for
alignment, overflow, overlap and truncation before reads.

The publisher declares 41 blocks and one next-token prediction layer. Validate
the metadata and build the text graph from blocks 0–39. Bind the 30 block-40
tensors by their inventoried dtype and extent and validate them in the same span
checks. Allocate and execute only text roles.

## Bindings

The [offline inventory replay](STATUS.md#gsq-rco-iq3_xxs-split-inventory) records exact names, shapes,
dtypes, offsets and byte spans. Of 882 required tensors, 577 match the released
Q4_K_M slot storage and 305 use different storage. All required storage
types have a core CPU reader. The original inventory at `4c63c9a` counted
140 tensors with missing IQ codecs.

| Roles | Tensors | Storage and CPU dispatch |
| --- | ---: | --- |
| Token embedding and PLE table | 2 | BF16 selected rows through retained handles. Shapes are `[248320, 2048]` and `[160003584, 128]`, at 4,096 and 256 bytes per row. Keep PLE ordering, duplicates, logical bounds and history. |
| Output head and mixer | 4 | Q6_K head `[248320, 2048]`, at 1,680 bytes per row, with packed Q8_K activation dot. Reuse BF16 and F32 mixer readers. |
| Attention and MoE hyper-connections | 240 | Reuse F32 norms and packed Q8_0 projections. Bind the 80 MoE projections currently expected as BF16 and retain the mix and injection equations. |
| Router and shared experts | 200 | Reuse F32 routing and Q8_0 shared projections. |
| Routed experts | 120 | Read only selected expert slices. Bind IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S and IQ3_XXS by role, dtype and shape. Cover `[256, 512, 2048]` and `[256, 2048, 512]` expert banks and charge actual packed bytes. |
| GDN and attention | 270 | Reuse BF16 and F32 readers. Route Q4_K, Q5_K, Q6_K and IQ4_XS to packed projections. IQ4_XS uses rank-two dispatch. Preserve GDN recurrence and attention cache behavior. |
| QSA indexer and PLE projections | 46 | Reuse BF16 projections and F32 norms. Bind PLE key and value as BF16. |

## Tiny consuming check

The model-free Windows CPU integration test `mixed_split_cpu_admission`
uses two tiny pinned GGUF parts with BF16 token and PLE rows, a Q6_K head,
an IQ3_XXS expert row, a rank-two IQ4_XS projection, and one skipped MTP
span. It checks exact BF16 lookup and projection bits against ggml
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`, ordered duplicates, and
retained-handle reads after both pathnames are replaced. Negative inputs
exercise wrong digest, wrong slot dtype or shape, malformed split, overlapping
or truncated MTP span, and out-of-range row. Authentication reads the whole
files. Role checks and bounds precede tensor payload loading and decode.

```powershell
cargo test --locked --offline -j 2 -p candle-transformers --test qwen4_mixed_split -- --nocapture
```

| Budget | Tiny test | Full candidate accounting |
| --- | --- | --- |
| Disk | 64 KiB of fixture files | 56,498,831,840 bytes for the pair before scratch and filesystem reserve. |
| Startup I/O | 128 KiB for authentication and directory reads | 56,509,838,784 logical bytes for hashing once and reading both directories. Meter fixed-weight initialization, subsequent demand reads and OS cache effects separately. |
| Memory | 8 MiB for admission and execution buffers | Keep the existing 5 GiB Windows Job cap. Fixed storage is 1,914,040,832 bytes before temporary copies. Count selected packed experts, decoded rows, committed and tentative caches, and workspace. Measure Job peak commit and process working set. |

## Low-level quantized storage compatibility

The public `QuantizedType` encoding methods now return `Result<()>` so read-only IQ
storage can refuse encoding. Update custom implementations to return a result
and propagate errors from direct callers. Explicit Metal dtype conversion is
fallible and refuses CPU-only formats. High-level `QTensor` encoding still
returns a result.

## Full-profile header replay

The Windows CPU replay reads only the two captured headers, verifies their
digests, and feeds their directories to the production binder and memory
planner. It checks all 882 required slots and 30 MTP extents, including refusal
of a missing text slot, a changed expert dtype, an overflowing MTP span and an
undersized memory budget. The replay validates the PLE lookup layout and the
40-block text limit. Native fixture tests cover the packed readers separately.

```powershell
$env:CANDLE_QWEN4_GSQ_HEADER_DIR = 'D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-inventory-20261206/inputs'
cargo test --locked --offline -j 2 -p candle-transformers --lib gsq_rco_binds_complete_inventory_without_model_payloads -- --ignored --nocapture
```

The slot TSV reproduces byte-for-byte via `gguf_inventory.py replay --slots-output`
from the same headers and pinned publisher allocation map. Its SHA-256 is
`f4950d6b5952e8e93ca4d4f47f2fffb64f155024419f3a38549ad9de71663b7f`.
A 128-token context and six-token chunk plan charges 2,635,294,736 bytes,
including 1,914,106,368 fixed bytes. The largest selected expert triple uses
1,351,680 packed bytes and the six-token selected-expert bound is 64,880,640
bytes. The parser read 11,006,895 header bytes. Full authentication and
directory parsing read 56,509,838,735 logical bytes before fixed-weight
initialization, as confirmed in the full run.

## Bounded Windows CPU qualification

Both full files matched the publisher size and SHA-256. The CPU reference
used pinned ggml `59b716523f1ba73be12a9f0f51eb4c072b7fa523` with its retained
AVX2 backend. Candle used Rust 1.97.1 x64 MSVC, MSVC 14.44.35207 and SDK
10.0.26100.0 in the original checkout.

| Schedule | Logit values exact | Ordered routing rows exact |
| --- | ---: | ---: |
| 5+1 control | 1,489,920 | 240 |
| 3+2+1 control | 1,489,920 | 240 |
| 30-token development case in five-token chunks | 7,449,600 | 1,200 |

Each row matched all eight expert IDs and normalized weights. Both six-token
schedules produced identical logits and routes within each runtime. Candle
reset to the exact empty cache and reproduced the final cache, logits, routing
and selected-expert bytes on every replay. Oversized chunks and a continuation
past context 32 were refused with the existing session state intact.

The initial mismatch began at the layer-0 Q6_K output projection with identical
input. The ggml-compatible packed path now uses the generic integer grouping
and carries the activation mode to worker dots. All 10,240 projected values
and neighboring captured layer-0 matrices reproduced the reference exactly.

Candle peaked at 2,379,083,776 bytes of process working set and 2,407,284,736
bytes of Job commit within the 5 GiB cap. Windows reported 78,394,304,970
process read-transfer bytes for authentication, loading and inference. Each
of the three first passes requested 1,713,340,416, 2,001,321,984 and
6,270,181,376 packed expert bytes respectively, and reset repeated those
counts. Process read-transfer counters include cached operations.

The replay command, exact binaries, input hashes, raw comparisons and Job
terminals are recorded in the [Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-cpu-20261207/verification.json).

## Sealed short-answer quality

The comparison reused the same six short-answer cases and verified BF16
teacher captures as the frozen Q4_K_M verdict. Both split manifests, prompt
token IDs and original teacher receipts were revalidated and sealed before
candidate inference. Calibration sealed the exact GSQ-RCO binary and asset
identity before holdout. The bounded `qwen4` example selects the two-file
profile via `--gguf-dir <directory> --gguf-gsq-rco`.

| Profile | Calibration | Holdout | Model files (GiB) | Peak Job commit (GiB) | Load / prefill / decode (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO | 1/2 | 3/4 | 52.62 | 2.26 | 171.5 / 234.1 / 8.4 |
| Frozen Q4_K_M | 1/2 | 3/4 | 30.64 | 3.12 | 106.6 / 26.2 / 1.3 |

BF16 scored 1/2 and 3/4. All three produced the same 12 decision tokens
across the six cases, including terminal decisions. The material and
temperature cases failed the frozen exact-word labels for all three.
GSQ-RCO preserved every BF16-correct holdout and passed the gate. Timings
sum six independent starts per profile, with Q4_K_M timings taken from
the archived run. Both profiles used the same 32-position context,
five-token chunks, and 5 GiB Job cap.
[Case comparison](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-quality-20261207/comparison.json) ·
[Frozen inputs, executable identities and Job receipts](D:/Compact_Evidence/candle/runs/qwen4-gsq-rco-quality-20261207/verification.json).

---
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record full pinned GSQ-RCO CPU slot admission
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record real GSQ-RCO Windows CPU parity, reset and residency
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record sealed GSQ-RCO quality and historical Q4_K_M comparison
