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
| Startup I/O | 128 KiB for authentication and directory reads | Up to 56,509,838,784 logical bytes for hashing once and reading both aligned directories. Meter fixed-weight initialization, subsequent demand reads and OS cache effects separately. |
| Memory | 8 MiB for admission and execution buffers | Keep the existing 5 GiB Windows Job cap. Fixed on-disk payload is 1,914,040,832 bytes. Fixed resident weights use 1,914,106,368 bytes. Count selected packed experts, decoded rows, committed and tentative caches, and workspace. Measure Job peak commit and process working set. |

The 65,536-byte PLE convolution is stored as BF16 and retained as 131,072
bytes of F32 coefficients. The aligned directory ceiling is 11,006,944
bytes. The parser consumed 11,006,895 directory bytes, 49 below that ceiling.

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

## Single routed-down ternary row

The Windows CPU witness binds layer 39, expert 90, output row 0 of the
publisher BF16 `experts.down_proj` tensor at revision
`849378c8db0d4537b7c6731738147378729d8920`. The 512 input values come from
the matching publisher `decode.90.activated` tap. The sealed route selects
expert 90. Conversion uses four Prism `PTQ1_0` blocks (GGUF ID 143), with a
maximum-absolute scale per 128 weights and no Hadamard transform. The native
CPU dot takes F32 inputs and uses nearest-even Q8_0 groups of 32.

The independent Python scalar oracle reads the pinned source packet and
recovers the ternary digits using integer base 3. The Candle test checks all
112 packed bytes, the complete one-row GGUF, all 512 decoded F32 values and
the dot result `0x3e20d3b4`. The routed-down projection dispatches a packed
CPU `QTensor` and preserves its bytes after the call. A dense forward on the
same row differs. The test also refuses PTQ1_0 through the gate/up reader, an
out-of-range expert index and a nonfinite packed scale.

| One-row representation | BF16 | PTQ1_0 |
| --- | ---: | ---: |
| Logical packed weight storage (bytes) | 1,024 | 112 |
| Complete single-row GGUF (bytes) | 1,152 | 256 |

The existing GSQ-RCO inventory lists this role as IQ3_S, which uses 220
payload bytes per 512-value row. The component result leaves the pinned
package admissions and quality verdicts at their existing identities.

Reproduce with the retained layer-39 packet, a fresh ignored destination and
the bounded Windows runner recorded in the receipt.

```powershell
$source = 'D:/Compact_Evidence/candle/runs/qwen4-real-moe-20261204'
$packet = Join-Path (Get-Location).Path 'artifacts/qwen4/ternary-row-replay'
python -B tools/qwen4/ternary_row_oracle.py --source $source --output $packet
$env:CANDLE_QWEN4_TERNARY_ROW = $packet
cargo test --locked --offline -j 2 -p candle-transformers --lib qwen4_ternary_routed_down_row -- --ignored --nocapture
```

The 5 GiB Job replay regenerated all eight packet files byte-for-byte and
reran the exact compiled row test. The combined oracle and test peaked at
32.9 MiB of Job commit.
[Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-ternary-routed-row-20261210/verification.json)

The checked exporter also accepts row-major hard trits and exact unsigned
binary16 scale bits. It validates positive dimensions, complete 128-weight
groups, trits in `{-1, 0, 1}`, and finite nonnegative stored scales before
writing a fixture. A second 512-wide GGUF row uses asymmetric lane patterns,
scale boundaries and signed activation half ties. The native CPU reader
checks all 112 packed bytes and 512 decoded values. The packed dot checks
the generic GGUF nearest-even activation contract and the sidecar's
ties-away-from-zero contract separately. Both use the identity transform.
The v2 fixture adds an isolated F32 reciprocal witness. Ordinary Q8_0
rounds `maximum / 127` before taking its reciprocal, while the ggml path
divides `127 / maximum` directly. At this boundary the ordinary path
returns packed dot bits `0x3b1ac000` and ggml returns zero. The original
selected-row payloads are byte-identical.
[Windows CPU and compile-only CUDA receipt](D:/Compact_Evidence/candle/runs/qwen4-review-016ff64-native-20261210/verification.json)

```powershell
python -B tools/qwen4/ternary_row_oracle.py --selected --output "$packet/selected"
cargo test --locked --offline -j 2 -p candle-transformers --lib qwen4_ternary_routed_down_row_selected -- --ignored --nocapture
```

[Checked export receipt](D:/Compact_Evidence/candle/runs/qwen4-reviewed-cleanup-ptq1-20261210/verification.json)

## Authenticated layer-39 ternary expert

`Model::open_gsq_rco_with_ternary_expert` admits the pinned GSQ-RCO pair
through its existing binder. It also authenticates the single expert-90
down-projection sidecar, checks the original IQ3_S slice at that exact slot
and charges the resident packed bytes to the same memory plan. The router,
gate, up projection and all other packed weights come from the pinned pair.

The exporter reads the publisher BF16 matrix from the retained layer-39
packet and serializes hard trits with one FP16 scale per group of 128. The
CPU projection uses the identity transform and packed Q8_0 with ties away
from zero. The native tie test covers positive and negative half-ties and
zero separately. An independent decoder checked all 1,048,576 trits and
8,192 scales in the persisted artifact.

The sidecar holds 229,376 packed bytes, 221,184 fewer than the original
IQ3_S slice. The unchanged parent files and sidecar together use 229,376
more model-file bytes than the parent pair. Startup reads include sidecar
authentication and verification of the original slice. Inference reports
parent expert reads separately from use of the resident sidecar.

Rebuild the sidecar from the pinned publisher packet and original main
GGUF with `tools/qwen4/ternary_expert_export.py`. Its `manifest.json` records
the exact source slice, the two parent digests, the absolute file offset,
conversion policy, and packed payload hash.

The Windows CPU `5+1` replay matched all 240 retained route rows and their
weights. The first five tokens had zero ternary dispatches and reproduced
all 1,241,600 parent logits exactly. The sixth token selected expert 90 on
its own, issued one packed down projection and changed the logits. Context
refusal preserved the committed cache and counter. Reset repeated the full
result exactly. Corruption, truncation and an undersized sidecar budget
were refused before parent loading.

The loader accounted for 56,510,518,671 logical startup bytes. The first
six-token pass requested 1,712,889,856 parent expert payload bytes. The
packed expert stayed in CPU storage and the Job peaked at 2.24 GiB under
the 5 GiB limit.
[Windows CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-ternary-expert-20261210/verification.json)

### Frozen six-case sidecar regression

The bounded `qwen4` example selects the sidecar with
`--gguf-gsq-rco --gguf-ptq1-expert <file>`. The grading receipt binds its
layer, expert ID and SHA-256 to the exact parent and executable. The six
previously scored cases use the same pinned prompt IDs, 32-position context,
five-token chunks, and 5 GiB Windows Job cap. BF16 and GSQ-RCO reference
scores were reproduced from their sealed captures.

| Case | BF16, GSQ-RCO, and sidecar result | Natural prefill hits | Natural decode hits |
| --- | --- | ---: | ---: |
| Addition | Pass | 1 | 0 |
| Material | Fail | 0 | 0 |
| Subtraction | Pass | 2 | 0 |
| Multiplication | Pass | 1 | 0 |
| Division | Pass | 1 | 0 |
| Temperature | Fail | 0 | 0 |

All three scored 1/2 on calibration and 3/4 on the previously scored holdout.
The sidecar preserved all 12 decision tokens and matched every full
GSQ-RCO decision-logit row byte-for-byte. Expert 90 was used five times
across four cases during prefill. The six starts peaked at 2,431,614,976
bytes (2.26 GiB) of Job commit. The parent and sidecar model files total
56,499,061,216 bytes.

[Per-case comparison](D:/Compact_Evidence/candle/runs/qwen4-ternary-expert-quality-20261210/comparison.json) ·
[Windows verification receipt](D:/Compact_Evidence/candle/runs/qwen4-ternary-expert-quality-20261210/verification.json)

### Fresh natural decode-hit quality

The parent-only probe screened a predeclared 24-prompt literal-copy pool.
It froze the first two natural decode hits and first decode miss after
three prompts. The publisher tokenizer reproduced the selected prompt IDs.
The BF16 and GSQ-RCO references were sealed before the exact PTQ1_0 sidecar
ran. All nine cold Windows runs used a 48-position context, five-token
prefill chunks and a 5 GiB Job cap.

| Frozen case | BF16 | GSQ-RCO | PTQ1_0 | Sidecar prefill / decode hits |
| --- | --- | --- | --- | ---: |
| Lamp | Pass | Pass | Pass | 0 / 1 |
| Dog | Pass | Pass | Pass | 2 / 1 |
| Lunch control | Pass | Fail | Fail | 1 / 0 |

Both decode-hit cases reproduced the GSQ-RCO decision history, including
EOS, and passed the two-case holdout gate. The parent selected expert 90 at
zero-based input position 36 on both cases. The sidecar changed only decision
6's logit row for each case and preserved the selected period token. The
lunch response and its logits matched the GSQ-RCO miss exactly.

Peak Job commit was 3.05 GiB for BF16 and 2.26 GiB for both GSQ-RCO profiles.
This result covers the targeted punctuation decode in two literal-copy
prompts. [Per-case comparison](D:/Compact_Evidence/candle/runs/qwen4-ternary-decode-quality-20261210/comparison.json) ·
[Windows verification receipt](D:/Compact_Evidence/candle/runs/qwen4-ternary-decode-quality-20261210/verification.json)

### Content-token parent screen

The pinned Windows CPU parent screened all 24 frozen town/team
reordering prompts at 48 positions with five-token chunks. All 24
emitted at least two alphanumeric-bearing tokens. Expert 90 appeared
in prefill on 18 prompts and had zero selections across 131 decode
inputs. Nineteen cases finished at EOS and five reached their token
budget. The parent produced three rubric-correct answers.

The screen yielded 24 decode misses and zero qualifying content hits,
so the holdout remained unformed. No new BF16 or PTQ1 quality verdict
was produced. The unchanged sidecar and earlier punctuation verdicts
retain their existing evidence. The parent Job peaked at 2.26 GiB and
released all processes.
[Content-token screen receipt](D:/Compact_Evidence/candle/runs/qwen4-ptq1-content-decode-20261210/verification.json)

### Sentence-repair parent screen

A separate frozen pool asked the parent to replace a sentence's final
placeholder with a supplied word. All 24 prompts emitted at least two
alphanumeric-bearing tokens. The parent selected expert 90 on 13 of 186
decode inputs. Every selected decision was punctuation or Markdown
formatting. Eleven prompts were natural decode misses, and no prompt
qualified as a content-token hit. The parent matched three rubric labels.

The 48-position, five-token-chunk Windows CPU Job peaked at 2.26 GiB and
released all processes. Across the two fresh pools, the unchanged expert
had zero qualifying content-token hits over 317 decode inputs. This batch
ended at parent screening, before BF16 or sidecar grading.
[Sentence-repair screen receipt](D:/Compact_Evidence/candle/runs/qwen4-ptq1-sentence-repair-20261210/verification.json)

### Retained expert-90 decode controls

Independent readback of the pinned token bytes classified the 13
sentence-repair selections as three periods, four closing quotes and
six Markdown formatting tokens. Two rubric-correct cases give plain
period controls for a targeted continuation diagnostic.

| Frozen case | Generated prefix before decision | Input position | Decision row | Predicted token |
| --- | --- | ---: | ---: | --- |
| `repair-birds` | `Three small birds flew south` | 38 | 5 | `.` (13) |
| `repair-fish` | `The silver fish swam downstream` | 40 | 6 | `.` (13) |

Positions and rows are zero-based. The measured selections concern the
next token after those prefixes. Retain exact prompt IDs and generated
history when testing whether a lexical continuation can still route to
expert 90. The [screen diagnostics](D:/Compact_Evidence/candle/runs/qwen4-ptq1-sentence-repair-20261210/screen-diagnostics.json)
record all 13 decisions.

### Matched lexical continuations

The pinned GSQ-RCO parent reproduced the two period controls exactly
on Windows CPU, including prompt IDs, generated IDs, per-decision
logit hashes, routes and EOS. All four frozen copy prompts reproduced
the exact generated prefix IDs for their control and added a word
where the control predicted a period.

| Case | Decode row | Next token | Expert 90 rank of 256 | Margin to eighth |
| --- | ---: | --- | ---: | ---: |
| Bird control | 5 | `.` (13) | 8 | 0 |
| Bird, today | 5 | ` today` (3242) | 192 | −0.00702746 |
| Bird, together | 5 | ` together` (3658) | 192 | −0.00721930 |
| Fish control | 6 | `.` (13) | 2 | +0.00347170 |
| Fish, fast | 6 | ` fast` (4778) | 205 | −0.00510433 |
| Fish, today | 6 | ` today` (3242) | 190 | −0.00569462 |

The margin is the expert's FP32 probability minus the probability
of the eighth selection, before the selected weights are renormalized.
Ties favor the lower expert ID. On the next decode row of each contrast,
expert 90 ranked first and the parent predicted a period. Across all
43 decode rows, all six selections predicted a period.

The 48-position, five-token-chunk parent Job peaked at 2.264 GiB and
released every process. Both the child and Job runner exited zero.
The [diagnostic receipt](D:/Compact_Evidence/candle/runs/qwen4-ptq1-matched-continuation-20261211/verification.json)
binds the exact trace and tested tree `8059eca76417dcf85f1ec196f69f483dc0976bb8`.
The expert-90 content screen is closed at this measured scope. The
[successor census](#successor-census-result) uses these six cases as
development data.

### Retained inputs for the successor census

The [clean six-case replay](D:/Compact_Evidence/candle/runs/qwen4-ptq1-matched-publish-20261211/clean-cpu-replay.json)
binds the frozen parent probe and its 43 decode rows. The retained trace
contains the next token and expert-90 rank, margin and membership. The
census below adds all eight selected IDs at each row.

The [BF16 layer-39 packet](D:/Compact_Evidence/candle/runs/qwen4-real-moe-20261204/packet/probe.json)
at revision `849378c8db0d4537b7c6731738147378729d8920` maps 36 expert IDs
to the authenticated `experts.down_proj` bank. The bank contains 36 BF16
matrices of 2,048 by 512 values. The eligible pool is the 35 packet IDs
other than 90. Preserve the packet's expert-to-matrix order.

| Retained file | SHA-256 |
| --- | --- |
| `probe.json` | `17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e` |
| `weights.safetensors` | `6e4f3d1f09f93f904566335242c9cf323c0654e7581100674de5d90667fa6abb` |

### Successor census result

The single parent-only replay reproduced all six retained traces,
including their decision logit hashes. It captured eight unique expert
IDs on each of 43 decode rows. All four copy prompts matched their
frozen prefixes and emitted an ordinary word at the aligned decision.

| Continuation | Eligible IDs at the added-word decision |
| --- | --- |
| Bird, today | None |
| Bird, together | 162 |
| Fish, fast | None |
| Fish, today | None |

The frozen 35-expert pool produced a **bounded no-go**. It had no
candidate with coverage in both continuation families. The 5 GiB
Windows CPU Job peaked at 2.264 GiB, exited zero and released every
process. [Census receipt](D:/Compact_Evidence/candle/runs/qwen4-successor-census-075eae8c-20261211/verification.json)

The captured routes give a concrete lead outside that pool. Expert 103
had three added-word hits spanning both families and no selection on
any `repair-fish` decode row. Among the out-of-pool experts with coverage
in both families and a whole-case miss, it ties for the most qualifying
cases and wins on lower ID.

### Expert 103 sidecar admission

The [source receipt](D:/Compact_Evidence/candle/runs/qwen4-expert103-source-auth-a0b66321-20261211/verification.json)
authenticates the 2,048 by 512 BF16 matrix and matching IQ3_S parent
slice. Two exports produced identical 229,376-byte PTQ1_0 payloads.
The [profile lock](ptq1-expert-103.lock.json) records the payload and
parent fingerprints. For GSQ-RCO, pass `--gguf-ptq1-expert-id 103`
alongside `--gguf-ptq1-expert <file>`. Omitting the selector retains
the expert-90 profile.

The packed CPU row witness compares the admitted payload to the scalar
oracle. Model-free checks cover a matching route, a route miss, failed
forward accounting, reset, and refusal of modified or mismatched bytes.
[Admission receipt](D:/Compact_Evidence/candle/runs/qwen4-expert103-admission-a0b66321-20261211/verification.json)

### Expert 103 parent screen

The frozen 12-case copy pool produced content-token hits on every case.
Expert 103 appeared on 69 of 100 cached decode rows, with 47 qualifying
content decisions and zero exercised case-level misses. The Windows CPU
Job peaked at 2.264 GiB under the 5 GiB limit, both exits were zero, and
cleanup passed. The screen exhausted its pool before reference or sidecar
inference. Keep the first hits, `swallows` and `trout`, fixed for a follow-up
with a separately frozen miss-control pool.
[Screen receipt](D:/Compact_Evidence/candle/runs/qwen4-expert103-quality-a0b66321-20261211/verification.json).

### Expert 103 sealed CPU quality

The first entry in the separate frozen repair and short-answer pool,
`mend-koi`, reached eight cached decode steps with zero expert-103
selections in the parent. The two holdouts, `swallows` and `trout`, kept
their original prompts, labels, tokenizer IDs, and designated decisions.
BF16 and GSQ-RCO references were sealed before loading the 229,376-byte
PTQ1_0 sidecar. The runtime receipt binds the exact working tree,
executable, and asset pins to base `11ab09fa`.

| Case | Expert-103 packed decode calls | Designated calls on shared history | Parent versus sidecar max logit difference |
| --- | ---: | ---: | ---: |
| `mend-koi` | 0 | 0 | 0.0000 |
| `swallows` | 6 | 4 of 4 | 0.3223 |
| `trout` | 5 | 3 of 3 | 0.2897 |

BF16, GSQ-RCO, and PTQ1_0 each passed both holdout labels. All three
missed the exact calibration label, so that case qualifies as a routing
control. It had three packed prefill calls and zero packed decode calls
with PTQ1_0. The logit comparisons use shared token histories. The Windows CPU
runs used a 48-position limit and five-token prefill chunks, peaked at
3.053 GiB under the 5 GiB Job cap, and verified cleanup.
[Qualification receipt](D:/Compact_Evidence/candle/runs/qwen4-expert103-control-11ab09fa-20261211/verification.json).

### PTQ1 grading and replay

The native capture reports `prefill_route_rows` and `decode_route_rows`
alongside the successful packed down-projection calls for each stage.
Route rows come from the router's selected IDs. Calls are counted after
the packed operation succeeds. A forward commits both counts with the
cache and position. Reset clears them. New grading requires both stages
and records the counts separately as `ptq1_route_rows` and
`ptq1_natural_dispatches`.
Job exits and memory counts must be JSON integers. Cleanup flags must be
JSON Booleans. Each case and stage is checked independently. Routed
prefill requires a packed call, which may cover several rows. Cached
decode requires one packed call per routed row. An unrouted stage
requires zero calls.
Sealed archive replay preserves the original verdict.

The content probe excludes protocol and reserved IDs through the pinned
tokenizer before testing for ASCII letters or digits. A case needs at
least two ordinary content tokens. A routed selection qualifies only
when its aligned decision also emits an ordinary content token. A later
quality run must bind a successful packed call to each designated
content decision in its trace.
[Proof-repair receipt](D:/Compact_Evidence/candle/runs/qwen4-proof-repair-075eae8c-20261211/verification.json)

For the fresh expert-103 screen, set `parent_expert_id` to `103` and
`content_only` to `true` in the parent-only probe. The trace identifies
the requested expert and reports the number of cached decode steps. A miss
requires at least one such step and no selection of the expert at any step.
For the sealed sidecar trace, set `sidecar_expert_id` to `103` in place of
the parent selector. Bind the designated parent decisions to the sidecar's
`decode_call_indices` on identical generated history.
[Screen and grader checks](D:/Compact_Evidence/candle/runs/qwen4-expert103-screen-review-a0b66321-20261211/verification.json).

The pinned expert-90 Windows CPU fixture reports zero rows and calls for
the five-token prefill and one of each for the final token. A head refusal
after packed execution and a context refusal both preserve the committed
cache, position and counts. Reset clears the counts and exactly reproduces
the trace on replay.

The retained dog case reproduced its prompt IDs, full decision logits and
EOS with two selected rows and two packed calls during prefill, plus one
selected row and one packed call during decode. The warm replay matched
both stages exactly. The Jobs peaked at 2.24 GiB for the fixture and
2.26 GiB for the example under the 5 GiB limit.
[Native counter receipt](D:/Compact_Evidence/candle/runs/qwen4-ptq1-native-counters-20261210/verification.json)

New grading marks a split with zero successful packed sidecar calls as
`ptq1_usage: "unexercised"`. A holdout with that result fails the quality
gate even if all task answers match BF16. Text scores and per-case dispatch
counts are still available for diagnosis.

To replay a sealed v3 holdout, pass the archived verdict and digest via
`--legacy-verdict` and `--legacy-verdict-sha256` along with the original
candidate runner receipt, calibration verdict and selection receipt.
The replay authenticates those inputs and reproduces the archived result
without issuing a new quality verdict. Historical captures created before
route-row instrumentation retain their original dispatch-only evidence. See the
[evaluator command](STATUS.md#frozen-cpu-compression-evaluation).

---
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record full pinned GSQ-RCO CPU slot admission
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record real GSQ-RCO Windows CPU parity, reset and residency
AI-edited: 2026-12-07 | agent=Codex/root | task=work | change=record sealed GSQ-RCO quality and historical Q4_K_M comparison
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record the pinned ternary routed-down row and packed CPU dot
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record the authenticated PTQ1_0 expert binding and storage tradeoff
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record frozen PTQ1_0 regression scores and natural route coverage
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record fresh parent-selected decode-hit grades and resource limits
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=explain GSQ-RCO accounting and document checked hard-trit replay
AI-edited: 2026-12-10 | agent=Codex/root | task=cleanup | change=document no-dispatch grading and archived holdout replay
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=define independent PTQ1 route-row and packed-call evidence
AI-edited: 2026-12-10 | agent=Codex/root | task=dropin | change=record verified reciprocal arithmetic and fresh capture checks
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record finite expert-90 parent routing coverage for the two-field cohort
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record decode routing and token classes for sentence repair
AI-edited: 2026-12-11 | agent=Codex/root | task=recheck | change=bind the next diagnostic to two plain-period routing controls
AI-edited: 2026-12-10 | agent=Codex/root | task=work | change=record exact controls and the matched lexical continuation results
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=close the expert-90 screen and bind the fresh grading and tokenizer contracts
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=bind retained source expert eligibility and the missing route capture
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=retain the exact six-case successor census and its bounded no-go
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=record the expert-103 locked profile and packed CPU witness
AI-edited: 2026-12-11 | agent=Codex/root | task=cleanup | change=record the parent selector, exercised miss and fresh decode call rule
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=record the exact expert-103 parent screen and missing control
AI-edited: 2026-12-10 | agent=Codex/root | task=closeout | change=retain the matched expert-90 continuation evidence
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=record the sealed expert-103 control and fixed CPU holdout grade
