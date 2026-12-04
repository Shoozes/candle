# Qwen4-35B-A3B status

## Current boundary

Selected on 2026-12-04. Source work starts at Candle
`4ceed120d82f6b1334099e3cfc1e5bb80abe9dda` and the checkpoint revision in
[sources.lock.json](sources.lock.json). Qwen4 has its own model namespace under
the existing Qwen overlay. The **CPU PLE layer, gated residual, routed/shared
MoE and Gated DeltaNet** now have tiny FP32 and BF16 fixture proof. End-to-end inference, generation,
CUDA, GGUF loading and ternary conversion remain open.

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
- `tools/qwen4/intake.py`: pinned metadata/header acquisition and offline
  inventory verification. The only allowed weight payload reads are 35 I64
  values, totaling 280 bytes. Ignored HTTP ranges are rejected before body read.
- `tools/qwen4/ngram_oracle.py`: pinned reference helper extraction plus two
  independently expressed EOS/history calculations. It needs only Python's
  standard library. The checked-in golden is reproducible from pinned sources.
- Native Windows LF checkout rules, bounded source reads, cached offline reuse,
  and idempotent output publication preserve byte identities and prior evidence.

## Executed evidence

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

## Next task

The next task is the [standalone CPU QSA indexer](TODO.md#q4-3-tiny-complete-cpu-model-and-tokenizer).
The source-reuse map
includes recent inference implementations and their regression fixes. Preserve
their tests and verify released-checkpoint dimensions rather than assuming
older `qwen4_exp` configurations or model registration are interchangeable.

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
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-ple-foundation | change=record native Windows and offline golden replay results
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-ple-review | change=record exclusive intake replay and select the row reader gate
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-ple-reader | change=record bounded BF16 read and Windows file handle proof
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-ple-layer | change=record FP32 and BF16 CPU layer parity and transactional failure proof
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-cpu-moe | change=record Windows router and expert parity and the deterministic tie rule
AI-edited: 2026-12-04 | agent=Codex/root | task=qwen4-cpu-gdn | change=record grouped GDN component parity and detached caches
