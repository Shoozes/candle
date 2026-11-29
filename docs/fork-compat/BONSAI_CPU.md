# Bonsai CPU format foundation

Candle core has packed storage and scalar Windows CPU execution for
`Q1_0`, group-64 `Q2_0`, `PQ2_0` and `PTQ1_0`. `QTensor` decodes
selected rows into F32. CPU projections reuse the row-wise or tiled
scheduler with independent 32-value Q8_0 activation blocks. Each 128-value
weight block uses four activation blocks, and Q2_0 uses two. Activation
scales follow the existing Candle Q8_0 execution option.

| GGUF type | ID | Values per block | Bytes per block | Decoded codes |
| --- | ---: | ---: | ---: | --- |
| Q1_0 | 41 | 128 | 18 | −1, +1 |
| Q2_0 | 42 | 64 | 18 | −1, 0, +1, +2 |
| PQ2_0 | 142 | 128 | 34 | −1, 0, +1, +2 |
| PTQ1_0 | 143 | 128 | 28 | −1, 0, +1 |

Q1_0, Q2_0 and PQ2_0 store a little-endian FP16 scale before the
least-significant-first codes. PTQ1_0 stores 24 bytes for 120 trits, two
bytes for the final eight trits, then its FP16 scale. The scalar order is
five trits across 16 lanes, five across eight lanes, then four across two
lanes. PTQ1_0 uses this order for both row decoding and integer dot products.
The reference-based float encoders serve deterministic fixtures and tensor
tooling. Importance-matrix quantization returns an error for all four
dtypes. PTQ1_0 also has CUDA packed lookup and matmul for the
[qualified Bonsai 2 tied-head path](../qwen35/STATUS.md#bonsai-2-2b-ptq1_0-cuda).
Q1_0, group-64 Q2_0 and PQ2_0 use CPU storage.

## GGUF admission

The reader checks the low-bit tensor row width, checked byte extent and
aligned directory offsets. For ID 42 it compares the span to the obsolete
Prism group-128 extent as well as the current group-64 extent. The final tensor
may end at the exact payload length or at the padded length. A group-128
match or a span compatible with both layouts is refused. A tiny group-64
tensor with a 128-wide row can be ambiguous under 32-byte padding. The
writer validates `general.alignment` before emitting bytes and uses the
same alignment for the header, tensor offsets, padding and Q2_0 ambiguity
check. Both float quantizers and raw construction reject zero-sized low-bit
dimensions. Raw construction expects the caller to have selected the
current layout and validates the exact byte length.

## Source and artifact pins

Format and arithmetic reference is Prism's MIT-licensed llama.cpp at
`41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`.
[Block definitions](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/ggml/src/ggml-common.h),
[scalar codecs](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/ggml/src/ggml-quants.c),
[scalar CPU dots](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/ggml/src/ggml-cpu/quants.c).

The directory inventories came from bounded byte ranges on revision-pinned
GGUFs. The file identities and header hashes are in the
[inventory receipt](D:/Compact_Evidence/candle/runs/bonsai-cpu-codecs-20261129/headers.jsonl).

| Artifact | Tensor inventory | Transform metadata |
| --- | --- | --- |
| [Bonsai 1.7B Q1_0](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/blob/210a9e99f79cb184909d49595906526eb2b3dd9a/Bonsai-1.7B-Q1_0.gguf) | 113 F32, 197 ID 41 | No Prism transform keys |
| [Ternary Bonsai 1.7B Q2_0_g64](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/blob/40e40ecfe50bdfab51628042b1f8f4e97f08acd0/Ternary-Bonsai-1.7B-Q2_0_g64.gguf) | 113 F32, 197 ID 42, group 64 | No Prism transform keys |
| [Legacy Ternary Bonsai 1.7B Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/blob/40e40ecfe50bdfab51628042b1f8f4e97f08acd0/Ternary-Bonsai-1.7B-Q2_0.gguf) | 113 F32, 197 ID 42, group 128 | No Prism transform keys |
| [Ternary Bonsai 2 2B Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/blob/a6032a5089ac27e96be3a80c7b42d1ad0bd89887/Ternary-Bonsai-2-2B-Q2_0.gguf) | 169 F32, 151 ID 42, group 64 | Hadamard v2, block 512, explicit signs, tied output |
| [Ternary Bonsai 2 2B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/blob/a6032a5089ac27e96be3a80c7b42d1ad0bd89887/Ternary-Bonsai-2-2B-PQ2_0.gguf) | 169 F32, 151 ID 142, group 128 | Hadamard v2, block 512, explicit signs, tied output |
| [Ternary Bonsai 2 2B PTQ1_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/blob/a6032a5089ac27e96be3a80c7b42d1ad0bd89887/Ternary-Bonsai-2-2B-PTQ1_0.gguf) | 169 F32, 151 ID 143, group 128 | Hadamard v2, block 512, explicit signs, tied output |

The PQ2_0 and PTQ1_0 header hashes and observed spans are in the
[Prism-format inventory](D:/Compact_Evidence/candle/runs/bonsai-prism-codecs-20261129/headers.jsonl).

The two 1.7B ternary files report the same architecture, dtype ID, file type
and quantization version. Their first ID-42 tensor spans 87,361,344 bytes in
the current file and 82,507,936 bytes in the legacy file.

## Scope of proof

`candle-core/tests/bonsai_cpu_tests.rs` checks packed bytes, scales, every
code position, selected lookup rows, decode and prefill arithmetic, writer
round trips, and rejection of legacy, ambiguous and malformed files.
The pinned Prism C scalar functions independently generate the 78 fixed
PTQ1_0 fixture bytes and the two-block Q8_0 dot results used by the Rust
fixtures. Three cyclic inputs cover every value and trit position. The
shared fixture also checks F32, F16 and BF16 CPU activation paths and
preserves the original Q1_0 and Q2_0 cases. Native MSVC verification passed
all seven Bonsai tests and 72 neighboring GGUF and quantization tests, with
two benchmarks ignored. The maintained CPU library checks and strict
Candle core Clippy passed.
[Prism-format verification receipt](D:/Compact_Evidence/candle/runs/bonsai-prism-codecs-20261129/summary.json).

The alignment and shape cleanup reproduced three failing cases and then
passed all 82 focused Windows tests, with two benchmarks ignored. The
maintained CPU libraries, `tensor-tools` and strict core Clippy passed.
[GGUF cleanup receipt](D:/Compact_Evidence/candle/runs/bonsai-gguf-cleanup-20261129/summary.json).

## Original Qwen3 CPU path

The original Qwen3 loader keeps Bonsai token embeddings packed and decodes
the requested rows. A missing `output.weight` shares the embedding's packed
allocation with the head. An explicit head must load successfully and have
the same vocabulary and hidden dimensions as the embedding table. The
original loader reports an error for Prism Hadamard metadata.

Use the matching local tokenizer with the original Qwen3 example.

```powershell
cargo run --locked --offline -p candle-examples --example quantized-qwen3 -- --cpu --model bonsai.gguf --tokenizer tokenizer.json
```

The miniature Q1_0 and group-64 Q2_0 checkpoints exercise explicit and tied
heads, prefill, cached single-token decode and reset. Their independent
scalar oracle follows the pinned
[Prism Qwen3 graph](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/src/models/qwen3.cpp)
and Q8_0 activation quantizer. The tests also cover ordinary Q4_K and Q8_0
embedding lookups and the load error for a present invalid output head.
These fixtures use nonzero F32 layer projections with quantized embedding
and output weights. Windows MSVC passed all five focused tests, the maintained
CPU library checks and strict Transformers Clippy. The native example
processed six prompt tokens and ran two cached decode steps using a local
miniature Q1_0 GGUF and tokenizer.
[Original Qwen3 verification receipt](D:/Compact_Evidence/candle/runs/bonsai-qwen3-loader-20261129/summary.json).

## Bonsai 2 and 2.5 hybrid CPU text

The Qwen hybrid loader validates Prism's Hadamard metadata and binds each
declared weight to its projection or embedding row lookup. A forward
projection applies explicit signs before the normalized block Hadamard.
An inverse embedding lookup applies the Hadamard before the signs. A grouped
recurrent output is reordered from tiled to grouped heads before either
forward operation.

Version 2 shares the packed latent token table with the output head.
Version 1 supports the explicit output head and an independent inverse lookup.
Admission rejects incomplete sign tables, undeclared low-bit weights,
incompatible block sizes and transform names outside the implemented graph.
The admitted profile is non-MTP CPU text.
[Prism shared-head reference](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/docs/development/hadamard-tied-output.md).

The pinned Bonsai 2 2B PTQ1_0 header admitted 320 tensors with a version 2
tied latent head and 512-wide blocks. The pinned non-MTP Bonsai 2.5 27B
PTQ1_0 header admitted 851 tensors with a version 1 explicit head,
1024-wide blocks and grouped recurrent output. The directory replay used
header bytes and declared file extents. [Header inventory](D:/Compact_Evidence/candle/runs/bonsai-hadamard-qwen35-20261129/headers.jsonl).

Asymmetric miniature hybrid fixtures matched the independently unfolded
reference through recurrent and attention projections, cached logits and
reset. The tests also check mixed-sign order, shared packed allocation,
malformed metadata, coverage of packed weights and the text-only boundary.
Windows MSVC passed 23 tests, including the separate two-header replay.
Maintained CPU library checks and strict Transformers Clippy passed.
[Hybrid CPU verification receipt](D:/Compact_Evidence/candle/runs/bonsai-hadamard-qwen35-20261129/summary.json).

### Bonsai 2 2B PTQ1_0 Windows CPU qualification

The pinned 429,183,456-byte GGUF matched SHA-256
`36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`.
Native Windows MSVC passed the fixed four-token prefill and two forced
cached decode steps against the pinned Prism llama.cpp CPU source with
one-token prefill microbatches. Both engines produced greedy IDs
`369, 198, 16`. Maximum absolute log-probability errors over Prism's
top ten were 0.015041, 0.048403 and 0.027514 under the 0.05 limit.
Both engines reproduced all three full logit rows bit-for-bit after reset.

After replay, all 151 live CPU PTQ1_0 allocations still matched their GGUF
payloads byte-for-byte. They occupied 411,271,168 bytes (392.2 MiB), with one
shared packed allocation for the embedding and output head. The same
weights expanded to F32 would occupy 7,520,387,072 bytes.

Prism's batched prefill differed from its tokenwise schedule by 0.054093
at the first cached step. Candle's batch-reference comparison reached
0.061589 at that step. This qualification covers the matching tokenwise
CPU schedule and the tested 32-position configuration. The retained CPU
logits are the reference for the [RTX 4090 qualification](../qwen35/STATUS.md#bonsai-2-2b-ptq1_0-cuda).
[Qualification receipt](D:/Compact_Evidence/candle/runs/bonsai2-2b-cpu-20261129/summary.json).
[Bonsai queue](../lfm2-vl/TODO.md#bonsai-packed-text-follow-ups).

---
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai-cpu-codecs | change=record the first packed CPU format contract
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai-prism-codecs | change=record PQ2_0 and PTQ1_0 layout and fixture proof
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai-gguf-cleanup | change=record writer alignment and low-bit shape verification
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai-qwen3-loader | change=record the original packed Qwen3 CPU path
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai-hadamard-qwen35 | change=record the folded hybrid CPU text contract
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-2b-cpu | change=record pinned checkpoint parity, reset and packed residency
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-review-cleanup | change=route the CPU contract to the qualified packed CUDA path
