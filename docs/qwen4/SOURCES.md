# Qwen4 pinned sources

The semantic authority is the official Qwen4 MoE Transformers implementation
and the selected checkpoint. Other inference engines provide independent
references, loading approaches, optimized kernels and failure tests. Their
tests were inspected, not run here. Exact path/blob inventories and recent
fixes are retained in [upstream-reuse.json](upstream-reuse.json).

| Repository / artifact | Revision | Role |
| --- | --- | --- |
| Qwen/Qwen4-35B-A3B | `849378c8db0d4537b7c6731738147378729d8920` | Actual config, index, tokenizer source, headers and35 integer buffer values |
| huggingface/transformers | `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c` | `qwen4_moe/modeling_qwen4_moe.py` and configuration; official hash/history and numerical semantics |
| ggml-org/llama.cpp | `59b716523f1ba73be12a9f0f51eb4c072b7fa523` | QWEN4EXP graph, official class admission, GGUF conversion, lazy row reads and CPU/CUDA kernels |
| EricLBuehler/mistral.rs | `3de766de0d2742f8362eef532d76f2be354bf9aa` | MIT Qwen4-Exp Rust bindings, PLE and QSA implementations, CUDA kernels and lifecycle tests |
| ggml-org/Qwen4-35B-A3B-GGUF | `06c1bf24df22f0045948928730f4ac8169a81f30` | Apache-2.0 independent three-part Q4_K_M release; every part passed full SHA-256 |
| vllm-project/vllm | `a3c49484e71c8ade419e2a202c09ee28c04a00a1` | Plain gated-residual algebra, independent PLE/QSA oracles and cache regressions |
| sgl-project/sglang | `8026581a2bae38f8dbc0fde8212a82b8f7944060` | Host PLE storage, QSA eager reference and deterministic/state safety tests |
| ml-explore/mlx-lm | `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca` | Compact Exp model/checkpoint structure, tiny model and sparse/cache tests |

The exact acquisition allowlist and SHA-256 values are in
[sources.lock.json](sources.lock.json). The source lock records upstream whole
Safetensors digests as declarations; the metadata-only intake has **not** hashed
those113.65 GB payloads. It separately verifies every downloaded header digest
and the three small integer payload digests.

## Qwen4 hybrid CUDA provenance

The single-sequence hash and convolution indexing in `candle-kernels/src/qwen4.cu`
follow the [mistral.rs PLE kernels](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/cuda/qwen4_exp.cu).
Candle uses raw U32 history, a separate proposed history and the GGUF short
dot reduction. The Q6_K vocabulary projection follows Candle’s GGML-scoped
CPU activation and AVX2 lane ordering. The Q8_0 projections use Candle’s
existing ordered CUDA implementation.

The [resident expert implementation](RESIDENT_CUDA.md) uses the indexed
matrix selection in [ggml CUDA MMVQ](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cuda/mmvq.cu)
and the [IQ dot products](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cuda/vecdotq.cuh)
as references for packed signs, product grids and four-byte integer dots.
Candle retains Q8_K activations, first-maximum tie order, signed block sums
and the CPU's eight-lane final fold. The codebooks and
[ggml MIT notice](../../candle-core/src/quantized/iq_codebooks/LICENSE)
remain in candle-core.

The CUDA [top-k router](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cuda/topk-moe.cu)
and [indexed matrix multiplication](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cuda/mmq.cu)
informed the resident expert work. Candle ranks rounded probabilities
in one warp per token. A device schedule groups up to four columns per
expert and restores route order before the weighted sum. Its packed
integer dots keep the existing Q8_K arithmetic. The
[Q8_0 reference](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L273)
and [decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L556)
provide the [four-block KV fixture](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/byte-block.json).
This fixture checks bytes and decoded values. Full-model cache comparisons
use Candle's pinned F32 answers.

The [mistral.rs GGUF bindings](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/gguf/qwen4exp.rs)
and [Qwen4-Exp CUDA source](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/cuda/qwen4_exp.cu)
informed tensor mapping, PLE and grouped sparse attention. Candle uses
immutable KV pages, original sequence positions and the CPU softmax
reduction. Neither external runtime is linked or invoked by the example.

### mistral.rs license

```text
MIT License

Copyright (c) 2024 Eric Buehler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## First implementation attribution

`ngram.rs` is a fresh Candle-native integer implementation following the pinned
Qwen/Transformers semantics. The oracle extracts and executes only four exact
integer helper functions after validating the source hash; its history logic
is expressed as both a scalar shift translation and an independent segmented
window enumeration. No third-party model module or arbitrary remote code is
imported. The official source bears Qwen team / Hugging Face2026 copyright and
Apache-2.0 terms; its notices remain in acquired source files. The checkpoint
license is pinned and fetched as `checkpoint/LICENSE`.

The initial integer PLE implementation used the other repositories as source
and test references. The later GGUF arithmetic adaptations and their notices
are documented under [CPU layer fixture](#cpu-layer-fixture). Use the license
and copyright notice for the specific adapted file or kernel.

## Reuse decisions

The GGUF PLE adapter in `ngram.rs` is a Candle-native mapping of the
[pinned llama.cpp converter](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/conversion/qwen4exp.py)
and its writer's U32 geometry and U64 hash arrays. The
[pinned mistral.rs bindings](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/gguf/qwen4exp.rs)
provide a second reading of the schema. Both source repositories carry MIT
licenses. The adapter reuses Candle's checked GGUF metadata and PLE layout;
it contains no donor code or new dependencies. The source map records the
release artifact identities and the next admissible port boundaries.

- Use llama.cpp's released-class/tensor mappings, not inferred Qwen3 names.
- Use vLLM's plain gated-residual and QSA reference functions for small tensor
  oracles before adopting fused kernels.
- Use MLX's module/checkpoint organization as a compact cross-check, but retain
  HF numerical ordering and explicit vision/MTP scope.
- Use SGLang's host-table and padded-state regression lessons; do not assume
  pageable mappings can be directly accessed by every GPU backend.
- Reuse kernel ideas only behind admitted shape/type contracts. Add actual
 16Q/2KV GQA8 and4-head128-wide indexer fixtures for this checkpoint.

## GGUF PLE selected rows

The Candle reader uses IQ4_NL's 32-value blocks, 18-byte stride and
nonlinear codebook from the MIT-licensed llama.cpp snapshot pinned above.
Its CPU implementation is scoped to readback of the PLE table. The external
fixture records four byte ranges from the pinned Q4_K_M release. It uses a
scalar translation of the reference decoder, with separate packed and FP32
hashes. [Block decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2568-L2583) · [Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L1075-L1078) · [Selected-row witness](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-directory-20261205/selected-rows.json)

| Pinned Q4_K_M filename | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

## GGUF IQ3_XXS block fixture

The standalone fixture uses the MIT-licensed llama.cpp snapshot at
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`. It reads the pinned codebook
from `ggml-common.h` and calls the IQ3_XXS `to_float` entry point from the
retained Windows CPU `ggml-base.dll`. Both inputs are checked by SHA-256.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L1017) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2591) ·
[MIT license](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/LICENSE) ·
[Captured block and oracle hashes](D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-20261206/fixture/fixture.json).

Generate the fixture with `tools/qwen4/iq3_xxs_fixture.py`. Pass the
retained `block.bin` with `--block` for offline generation. Run the Rust
fixture against the resulting directory, using a fresh executable path.

```powershell
$env:CANDLE_QWEN4_IQ3_XXS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-20261206/fixture'
$probe = 'path/to/scratch/iq3_xxs_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq3_xxs_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ3_XXS CPU row fixture

The [core CPU witness](../../tests/fixtures/qwen4/README.md#iq3_xxs-core-cpu-witness)
reuses that packed row and its F32 activations. It adds independent ggml
outputs for half ties, a zero row and the swapped-block output column.
Run it through `cargo test --locked --offline -p candle-core --lib iq3_xxs`.

The row reuses the checked block and codebook above and reads one adjacent
98-byte block from the same pinned shard. The retained `b12973` Haswell DLL
at the same ggml revision packs the 512 fixed activations to Q8_K and invokes
the AVX2/FMA `vec_dot` entry. Both DLLs are checked by SHA-256. The fixture
compares the full row and both isolated block results on those packed bytes.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L3342) ·
[Fixture input and output hashes](D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-row-20261206/fixture/fixture.json).

Prepare a fresh row fixture with `tools/qwen4/iq3_xxs_row_fixture.py` or
reuse the retained bytes below. Use `--second-block` with the last 98 bytes
of `row.iq3_xxs` for offline regeneration.

```powershell
$env:CANDLE_QWEN4_IQ3_XXS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-20261206/fixture'
$env:CANDLE_QWEN4_IQ3_XXS_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-xxs-row-20261206/fixture'
$probe = 'path/to/scratch/iq3_xxs_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq3_xxs_row)' --cfg iq3_xxs_row tools/qwen4/iq3_xxs_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ3_S block fixture

The same MIT-licensed ggml revision supplies the 512-entry IQ3_S codebook
and the CPU `ggml_get_type_traits(21)->to_float` oracle. The configured
block has its own pinned tensor offset and digest.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L1052) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2623) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-20261206/fixture/fixture.json).

Add `--format iq3_s` to `tools/qwen4/iq3_xxs_fixture.py` to generate the
IQ3_S fixture. Pass its retained `block.bin` with `--block` for offline
generation.

```powershell
$env:CANDLE_QWEN4_IQ3_S_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-s-20261206/fixture'
$probe = 'path/to/scratch/iq3_s_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq3_s_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ3_S CPU row fixture

The pinned ggml Haswell DLL packs the same 512 fixed FP32 activations as
the IQ3_XXS row fixture and calls the IQ3_S AVX2/FMA packed kernel. The
Rust fixture checks the full row and both block results using the retained
Q8_K bytes. Both kernels use the same eight-lane accumulation order. The
IQ3_S result uses the unscaled horizontal sum.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L3466) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq3-s-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq3_s` to regenerate the
row fixture. Pass the last 110 bytes of `row.iq3_s` with `--second-block`
for offline regeneration.

```powershell
$env:CANDLE_QWEN4_IQ3_S_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-s-20261206/fixture'
$env:CANDLE_QWEN4_IQ3_S_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq3-s-row-20261206/fixture'
$probe = 'path/to/scratch/iq3_s_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq3_s_row)' --cfg iq3_s_row tools/qwen4/iq3_s_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ2_S block fixture

The pinned MIT-licensed ggml revision supplies the 1,024-entry IQ2_S
codebook and the CPU `ggml_get_type_traits(22)->to_float` oracle. The
codebook is retained as little-endian 64-bit words. Use `--format iq2_s`
with `tools/qwen4/iq3_xxs_fixture.py` to capture the block and reference,
and pass the retained `block.bin` with `--block` for offline regeneration.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L758) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2559) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-20261206/fixture/fixture.json).

```powershell
$env:CANDLE_QWEN4_IQ2_S_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-s-20261206/fixture'
$probe = 'path/to/scratch/iq2_s_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq2_s_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ2_S CPU gate row fixture

The pinned Haswell DLL packs 2,048 fixed activations once as Q8_K and
produces the full gate-row result and eight isolated block results. The
Rust fixture consumes the same packed bytes. It preserves the two scale
nibbles per group, the eight-lane FMA order and the final one-eighth scale.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L3157) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-s-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq2_s` to regenerate the
fixture. Pass the last 574 bytes of `row.iq2_s` with `--remaining-blocks`
for offline replay.

```powershell
$env:CANDLE_QWEN4_IQ2_S_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-s-20261206/fixture'
$env:CANDLE_QWEN4_IQ2_S_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-s-row-20261206/fixture'
$probe = 'path/to/scratch/iq2_s_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq2_s_row)' --cfg iq2_s_row tools/qwen4/iq2_s_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ2_XXS block fixture

The pinned MIT-licensed ggml revision supplies the 256-entry IQ2_XXS
codebook and the CPU `ggml_get_type_traits(16)->to_float` oracle. Use
`--format iq2_xxs` with `tools/qwen4/iq3_xxs_fixture.py` to capture the
block and reference. Pass the retained `block.bin` with `--block` for
offline regeneration.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L560) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2504) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-20261206/fixture/fixture.json).

```powershell
$env:CANDLE_QWEN4_IQ2_XXS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-20261206/fixture'
$probe = 'path/to/scratch/iq2_xxs_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq2_xxs_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ2_XXS CPU gate row fixture

The pinned Haswell DLL packs 2,048 fixed activations as Q8_K and
produces the full row and each of the eight block results. The Rust
fixture uses the retained packed bytes, reconstructs the eighth sign
for each octet, and applies the ggml AVX2/FMA accumulation order and final
one-eighth scale.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L2742) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq2_xxs` to regenerate
the fixture. Pass the last 462 bytes of `row.iq2_xxs` with
`--remaining-blocks` for offline replay.

```powershell
$env:CANDLE_QWEN4_IQ2_XXS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-20261206/fixture'
$env:CANDLE_QWEN4_IQ2_XXS_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xxs-row-20261206/fixture'
$probe = 'path/to/scratch/iq2_xxs_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq2_xxs_row)' --cfg iq2_xxs_row tools/qwen4/iq2_xxs_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ2_XS block fixture

The pinned MIT-licensed ggml revision supplies the 512-entry IQ2_XS
codebook and the CPU `ggml_get_type_traits(17)->to_float` oracle. Use
`--format iq2_xs` with `tools/qwen4/iq3_xxs_fixture.py` to capture the
block and its oracle. Use the retained `block.bin` with `--block` for
offline regeneration.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L627) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2532) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-20261206/fixture/fixture.json).

```powershell
$env:CANDLE_QWEN4_IQ2_XS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-20261206/fixture'
$probe = 'path/to/scratch/iq2_xs_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq2_xs_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ2_XS CPU gate row fixture

The pinned Haswell DLL packs 2,048 fixed activations as Q8_K and evaluates
the full row and each of the eight weight blocks. The Rust fixture shares
the packed activations and reproduces the ggml AVX2/FMA reduction with two
scale nibbles per group and a final one-eighth scale.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L2860) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq2_xs` to regenerate the
fixture. Use the last 518 bytes of `row.iq2_xs` with `--remaining-blocks`
for offline replay.

```powershell
$env:CANDLE_QWEN4_IQ2_XS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-20261206/fixture'
$env:CANDLE_QWEN4_IQ2_XS_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq2-xs-row-20261206/fixture'
$probe = 'path/to/scratch/iq2_xs_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq2_xs_row)' --cfg iq2_xs_row tools/qwen4/iq2_xs_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ1_M block fixture

The pinned MIT-licensed ggml revision supplies the 2,048-entry shared
IQ1_S codebook and the CPU `ggml_get_type_traits(29)->to_float` oracle
for IQ1_M. Use `--format iq1_m` with `tools/qwen4/iq3_xxs_fixture.py` to
capture the block and its oracle. Use the retained `block.bin` with
`--block` for offline regeneration.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L1135) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2691) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq1-m-20261206/fixture/fixture.json).

```powershell
$env:CANDLE_QWEN4_IQ1_M_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq1-m-20261206/fixture'
$probe = 'path/to/scratch/iq1_m_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq1_m_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ1_M CPU gate row fixture

The pinned Haswell DLL packs 2,048 fixed activations once as Q8_K and
evaluates the full row and each of the eight blocks. The Rust fixture
preserves the separate grid and signed-delta FMA accumulators and combines
them after the AVX2 horizontal reductions.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L3795) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq1-m-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq1_m` to regenerate
the fixture. Pass the last 392 bytes of `row.iq1_m` with
`--remaining-blocks` for offline replay.

```powershell
$env:CANDLE_QWEN4_IQ1_M_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq1-m-20261206/fixture'
$env:CANDLE_QWEN4_IQ1_M_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq1-m-row-20261206/fixture'
$probe = 'path/to/scratch/iq1_m_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq1_m_row)' --cfg iq1_m_row tools/qwen4/iq1_m_fixture.rs -o $probe
& $probe --test-threads=1
```

## GGUF IQ4_XS block fixture

The pinned MIT-licensed ggml revision supplies the 16-entry signed
IQ4_NL codebook and the CPU `ggml_get_type_traits(23)->to_float` oracle
for IQ4_XS. Use `--format iq4_xs` with
`tools/qwen4/iq3_xxs_fixture.py` to capture the block and its oracle.
Use the retained `block.bin` with `--block` for offline regeneration.
[Codebook](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h#L1120) ·
[Decoder](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c#L2759) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-20261206/fixture/fixture.json).

```powershell
$env:CANDLE_QWEN4_IQ4_XS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-20261206/fixture'
$probe = 'path/to/scratch/iq4_xs_fixture.exe'
rustc --test --edition=2021 -D warnings -O tools/qwen4/iq4_xs_fixture.rs -o $probe
& $probe --test-threads=1
```

## Packed IQ4_XS CPU QKV gate row fixture

The pinned Haswell DLL packs 2,048 fixed activations as Q8_K and evaluates
the full row and each of the eight weight blocks. The Rust fixture uses
the same packed bytes. It applies the signed 16-entry codebook and
six-bit group scales before the ggml AVX2/FMA reduction.
[Pinned packed kernel](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/x86/quants.c#L4086) ·
[Fixture hashes](D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-row-20261206/fixture/fixture.json).

Use `tools/qwen4/iq3_xxs_row_fixture.py --format iq4_xs` to regenerate the
fixture. Use the last 952 bytes of `row.iq4_xs` with `--remaining-blocks`
for offline replay.

```powershell
$env:CANDLE_QWEN4_IQ4_XS_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-20261206/fixture'
$env:CANDLE_QWEN4_IQ4_XS_ROW_FIXTURE = 'D:/Compact_Evidence/candle/runs/qwen4-iq4-xs-row-20261206/fixture'
$probe = 'path/to/scratch/iq4_xs_row_fixture.exe'
rustc --test --edition=2021 -D warnings -O --check-cfg 'cfg(test)' --check-cfg 'cfg(iq4_xs_row)' --cfg iq4_xs_row tools/qwen4/iq4_xs_fixture.rs -o $probe
& $probe --test-threads=1
```

## Eight-block GGUF prefix replay

The optimized Windows replay starts at `3880cc39` with the local admission
change and uses the three pinned GGUF files above. The
[input and weight manifest](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/inputs-and-fixed-weights.json)
binds the part hashes and the ggml revision. The
[verification receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/verification.json)
binds the candidate, toolchain receipts, executable hash, schedules and
resource results.

The verified
[block-3 witnesses](D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-20261205/text-reference)
and [blocks 4–7 witnesses](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205)
are reusable by hash. To regenerate blocks 4–7, copy the reference scripts
to a fresh run directory directly under `D:/Compact_Evidence/candle/runs`.
Create its `reference` and `text-reference` output directories. With
`$oracleRun` set to the new directory, run
`pwsh -NoProfile -NonInteractive -File "$oracleRun/run-oracle.ps1"`
from the original checkout at `3880cc39`. The recipe authenticates the
three GGUF parts and consumes the pinned block-3 residuals and retained
ggml CPU libraries. [Reference scripts](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/reference-recipe).

For Candle, copy the three admission replay scripts to a fresh run
directory directly under `D:/Compact_Evidence/candle/runs`. Keep the pinned
toolchain and offline Cargo cache available. The scripts set
`QWEN4_Q4KM_SPLIT` to the pinned model directory,
`QWEN4_GGUF_QSA_REFERENCE` to the retained block-3 `text-reference`
directory, and `QWEN4_GGUF_SECOND_QSA_REFERENCE` to the retained blocks
4–7 run root. To replay a regenerated oracle, set the last path in both
copied consumer scripts to the new oracle run root. With `$freshRun` set to
the new Candle replay directory, run these commands in order from
`C:/DevStuff/candle`. The first runs the two ignored released-weight
tests in release mode under a Windows Job. The second measures those tests
using the same optimized executable from the first run.

```powershell
pwsh -NoProfile -NonInteractive -File "$freshRun/run-proof.ps1"
pwsh -NoProfile -NonInteractive -File "$freshRun/run-runtime.ps1"
```

[Launcher](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/run-proof.ps1)
· [Compile and test script](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/compile-proof.ps1)
· [Runtime measurement script](D:/Compact_Evidence/candle/runs/qwen4-gguf-prefix-admission-20261205/run-runtime.ps1).

## Twelve-block GGUF prefix replay

The local `3880cc39`-based replay reuses the retained block-7 residuals,
the same authenticated Q4_K_M split and pinned ggml CPU build. It verifies
the 87 new tensor spans independently. The short oracle admits all
causally visible tokens, including the raw tail.
[Inputs and span hashes](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers8-11-20261205/inputs.json).

Copy the oracle and Candle replay scripts from the linked run to a new
sibling under `D:/Compact_Evidence/candle/runs`, with empty `reference`
and `text-reference` subdirectories. From `C:/DevStuff/candle` with the
verified source, run `run-oracle-final.ps1`, `run-proof.ps1`, and
`run-runtime.ps1` in order using `pwsh -NoProfile -NonInteractive -File`.
The runtime script sets `QWEN4_GGUF_THIRD_QSA_REFERENCE` to the new run
root and runs parity, layer-11 rollback and the earlier rollback control
as separate Jobs. [Scripts and terminal receipts](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers8-11-20261205).

For authenticated admission, replay `run-proof-final.ps1` and
`run-runtime.ps1` with the retained `part-pins.json`. The constructor
streams the complete split through a 1 MiB hash buffer, then uses those
opened files for tensor reads.
[Authenticated replay scripts and pins](D:/Compact_Evidence/candle/runs/qwen4-gguf-authenticated-split-20261205).

## Forty-block GGUF decoder replay

The oracle continues from the pinned block-11 residuals and authenticates
609 spans for blocks 12–39. Copy `prepare.py`, `compile-oracle.ps1`,
`run-oracle-final.ps1`, `compile-proof.ps1`, `run-proof.ps1`,
`run-runtime.ps1` and `part-pins.json` into a fresh sibling run. Create
`reference` and `text-reference/layer-N` for layers 15, 19, 23, 27,
31, 35 and 39. Run the oracle, proof and runtime launchers in that order
with PowerShell 7 from the original checkout. The runtime launcher sets
`QWEN4_GGUF_DECODER_REFERENCE` to the new run root.
[Scripts and authenticated input spans](D:/Compact_Evidence/candle/runs/qwen4-gguf-decoder-20261205).

## Released QSA cutoff replay

The layer-11 oracle expands the pinned six-row layer-10 witness into a
deterministic 2,052-row component input, then uses ggml projections and
masked attention. Copy the retained `prepare.py`, `oracle-body.c` and
`compile-oracle.ps1` into a fresh sibling run alongside the three launch
scripts. From the original checkout run `run-oracle-1g.ps1`, then
`run-proof.ps1`, then `run-runtime.ps1` with PowerShell 7. The last script
binds `QWEN4_GGUF_RANKED_QSA_REFERENCE` to that run.
[Recipes and receipts](D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-selection-20261205).

## CPU layer fixture

The GGUF CPU router reproduces `ggml_vec_dot_f32`, the AVX2 exponential
and softmax reductions from the pinned ggml `vec.cpp`, `vec.h` and
`simd-mappings.h`. The exponential follows the ggml adaptation of the
Arm optimized routine. The [ggml MIT notice](../qwen35/SOURCES.md) applies
to the adapted arithmetic. Router inputs, scores and selected weights are
retained in the [Windows CPU router replay](D:/Compact_Evidence/candle/runs/qwen4-gguf-bf16-fold-20261205/router-replay.json).

The GGUF Gated DeltaNet reuses the packed BF16 projection and the router's
FP32 dot reduction. Its convolution tap order, gated RMS reduction and
per-head state update follow the pinned ggml CPU operations in
`ggml-cpu/ops.cpp` and `vec.h`. The portable code retains Candle's existing
cache layout and is covered by the Windows GGUF prefix replay.

GGUF attention rounds the IMRoPE products separately. It keeps causal
slots and pads the reduction to 32 lanes, matching the pinned ggml CPU
masked arithmetic before Q8_0 output projection rounding.

The Candle implementation follows the pinned Transformers
[`modeling_qwen4_moe.py`](https://github.com/huggingface/transformers/blob/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
The fixture also cross-checks gated mix and combine against the pinned vLLM
[`hyperconnection.py`](https://github.com/vllm-project/vllm/blob/a3c49484e71c8ade419e2a202c09ee28c04a00a1/vllm/models/qwen4_exp/common/hyperconnection.py)
at blob `a6a5bb3be46b12dba95270a4f6c07e9119a72fca`. Both source files are
Apache-2.0. The exporter extracts the reference operations after verifying
their digests. It substitutes the synthetic BF16 table and a short cache
implementation for full checkpoint execution.

Use the fixture's recorded PyTorch version (`2.10.0.dev20250910+cu130`) on CPU
and compare the regenerated bytes with `tests/fixtures/qwen4/ple-layer-golden.json`.

```text
python -B tools/qwen4/ple_oracle.py --hf-source <modeling_qwen4_moe.py> --vllm-source <hyperconnection.py> --output <replay.json>
```

## CPU MoE fixture

The exporter verifies the pinned Transformers source and runs its router,
fused experts and shared branch on synthetic tensors. Use the fixture's
recorded PyTorch version and compare the result with
`tests/fixtures/qwen4/moe-golden.json`.

```text
python -B tools/qwen4/moe_oracle.py --source <modeling_qwen4_moe.py> --output <replay.json>
```

The fixture retains the raw PyTorch selection and verifies that its single
cutoff tie agrees with Candle's ascending-ID rule. PyTorch allows tied
indices to vary across calls or runtimes. [PyTorch top-k documentation](https://docs.pytorch.org/docs/2.15/generated/torch.topk.html#torch.topk)

## Released layer-39 MoE CPU probe

The prep command uses the pinned Transformers classes and derives the default
renormalization setting from the pinned configuration source when the
checkpoint omits it. It authenticates shards 31–33, routes against all 256
experts, and extracts the sorted union of selected expert slices. The
reference and native tests preserve the released expert-ID accumulation
order. The native probe checks the publisher's selected set before applying
Candle's stable order at tied scores.

```text
python -B tools/qwen4/moe_probe.py --input-dir <metadata-inputs> --shard-dir <pinned-shards> --source <modeling_qwen4_moe.py> --output-dir <packet>
cargo test --locked --offline -j 2 -p candle-transformers qwen4_moe_released_sparse_probe --lib -- --ignored --nocapture
```

Point the native test's `CANDLE_QWEN4_MOE_PROBE` at the packet. The receipt
records prefill and single-row decode conversion separately from logical
resident weights and measured Windows Job peak memory. FP32 uses the 2e-6
absolute plus 1e-5 relative bound, and BF16 uses 2e-4 absolute or two ULP.

For the optimized layer-39 profile, build with Cargo's release profile and
keep two Rayon threads. Set the `CANDLE_QWEN4_MOE_PROFILE` environment
variable to `cold`, `warm`, `changed`, or `decode` and run:

```text
cargo test --release --locked --offline -j 2 -p candle-transformers qwen4_moe_released_sparse_probe --lib -- --ignored --nocapture
```

Use a fresh test process for each cold sample. The other modes verify a
primer before each of seven measured calls. The changed primer is the pinned
decode row, with the same measured prefill as cold and warm. To capture peak
Job memory, run the test executable through the pinned Windows Job runner
with the [retained profile commands](D:/Compact_Evidence/candle/runs/qwen4-moe-direct-down-20261204/run-profiles.ps1).

The direct down path uses the locked default x64 FP32 backend's eight-lane
GEMV reduction for single-row experts and depth-ordered FMA for multi-row
experts. It admits contiguous BF16 weights, AVX2/FMA, wide outputs and one
short K panel. Strided weights, gradient tracking and alternate BLAS paths
use the existing projection. Recheck the rounding fixture after a GEMM
dependency or backend dispatch change.

## CPU Gated DeltaNet fixture

The exporter verifies the pinned Transformers model and
[`cache_utils.py`](https://github.com/huggingface/transformers/blob/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c/src/transformers/cache_utils.py)
at blob `cb1507ceb467f36065cd9a86c7fba11c92927a3b`. It extracts the layer,
CPU ShortConv and delta-rule functions, and linear attention cache operations.
The reference prefill uses its chunked computation. Cached single-token calls
use its recurrent computation. The fixture uses synthetic weights and the
recorded PyTorch version with one CPU thread.

```text
python -B tools/qwen4/gdn_oracle.py --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py> --output <replay.json>
```

Compare the replay with `tests/fixtures/qwen4/gdn-golden.json`.

## CPU QSA fixture

The exporter checks the same pinned Transformers model and compressed cache
source, then runs their actual indexer, RoPE, selection and compressed-state
update on synthetic tensors. It checks the pinned checkpoint configuration for
head geometry. Use the fixture's recorded CPU PyTorch version.

```text
python -B tools/qwen4/qsa_oracle.py --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py> --output <replay.json>
```

Compare with `tests/fixtures/qwen4/qsa-golden.json`. The width-8 fixture traces
projection, FP32 pooling, cast, normalization, group-start RoPE, and separate
raw and pooled cache state. The width-128 fixture uses the released four query
heads, one KV head and 64 rotary channels. Both exercise causality, full and
cached calls, reset, and competition for two complete groups. A separate
Candle test sets tied scores and checks the earlier-group tie rule.

## Released layer-39 indexed-attention probe

Use the two pinned shards 32–33. The exporter verifies each full shard
digest before publishing its selected BF16 weight ranges. It uses the
same pinned modeling and cache source as the CPU attention fixture.

```text
python -B tools/qwen4/attention_probe.py --input-dir <metadata-inputs> --shard-dir <verified-shards> --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py> --output-dir <probe>
```

Set the CANDLE_QWEN4_ATTENTION_PROBE environment variable to that probe
directory and run:

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_attention_released_weight_probe --lib -- --ignored --nocapture
```

The native test checks the recorded hashes and normalized and rotated
Q/K, main KV, indexer pool/tail, context, gate and output. Selection
compares the exact absolute ID sets per query because the implementations
can emit the members in different orders. BF16 values must be within
0.0002 absolute error or two BF16 ULP. The 15-row prefix uses both the
released budget of 2,048 and a separate selecting budget of eight.

## Released checkpoint tensor roles

Use the pinned metadata, headers and I64 constants already verified by
intake. The command reads only those inputs and writes the role map plus
a finite layer-0 Gated DeltaNet probe definition.

```text
python -B tools/qwen4/inventory.py --input-dir <metadata-inputs> --output <fresh-checkpoint-roles.json>
```

The output accounts for the released text vocabulary, vision and MTP
separately. Source spans use absolute half-open file offsets. The probe
records the original full-file hash declarations and only the nine
required weight ranges. An actual run still requires verified real
weight bytes and a same-weight reference runner.

## Q8 CPU loader slice

Add `--q8-layout-output <fresh-q8-layout.json>` to the role inventory command.
The policy uses native GGUF Q8_0 for shared-expert down weights, exact I64
SafeTensors for PLE constants, BF16 row shards for the PLE table, and BF16
SafeTensors for all other text roles. Q8_0 uses a finite nonnegative F16
scale and 32 signed bytes per block. The CPU projection accepts F32 rows.
Vision and MTP have their own profiles.

The loader accepts one shared down matrix plus a sidecar with the BF16
expert router and three I64 buffers in publisher tensor names. Supply
the expected matrix geometry and exact constants from the pin. The
fixture uses synthetic projection and router weights with the pinned
released constants.

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_q8 --lib
```

For the released layer-39 replay, point `CANDLE_QWEN4_MOE_PROBE` at the
authenticated MoE packet and `CANDLE_QWEN4_Q8_REPLAY` at a fresh output
directory. The test checks the packet and source ranges, writes and
reopens the GGUF and SafeTensors pair, and requires native Q8 dispatch
with F32 activations. Use a second fresh directory for byte replay.

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_q8_replays_released_layer39_shared_down --lib -- --ignored --nocapture
```

The persisted layers 38 and 39 profile takes its shared down and router
ranges from authenticated shard 32 at the pinned BF16 revision. The
layer-38 package reuses the pinned I64 PLE constants. The packer matches
the existing layer-39 package byte-for-byte before writing layer 38.
Both package and resident packed-payload digests are pinned separately.
[Input spans and hashes](D:/Compact_Evidence/candle/runs/qwen4-q8-layers38-39-20261205/packed-inputs.json) · [Reproduction script](D:/Compact_Evidence/candle/runs/qwen4-q8-layers38-39-20261205/prepare-package.py).

To exercise the connected mixed branch, set `CANDLE_QWEN4_Q8_SHARED_PACKAGE`
to the verified released replay output directory and keep
`CANDLE_QWEN4_MOE_PROBE` pointed to the original authenticated packet:

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_moe_released_q8_shared_branch --lib -- --ignored --nocapture
```

The test grades full-router IDs and routed output, asserts native packed
dispatch and compares the shared gate, gated branch and merge with BF16.

For routed Q8 down, use the authenticated MoE packet and the
[bounded optimized CPU runner](D:/Compact_Evidence/candle/runs/qwen4-routed-down-q8-20261204/closeout.json). Prefill creates a fresh GGUF and decode
reopens it. Names carry the original expert IDs. The MoE block uses the full
BF16 router and refuses a winning expert absent from the compact package.

## Released layer-0 Gated DeltaNet probe

Use the three files named in the checkpoint-role map from the pinned
checkpoint revision. The offline preparer authenticates each entire shard,
publishes only the nine selected tensor payloads and verifies bundle
readback. Use a fresh output directory for released inputs. Use the same
pinned modeling source and cache utilities as the GDN fixture.

```text
python -B tools/qwen4/gdn_probe.py prepare --input-dir <metadata-inputs> --shard-dir <pinned-shard-dir> --output-dir <fresh-packet>
python -B tools/qwen4/gdn_probe.py reference --input-dir <metadata-inputs> --output-dir <fresh-packet> --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py>
```

The reference emits the complete FP32 normalized query, key, log-decay and
recurrent cache, plus BF16 output and ShortConv cache for each step. Use
2e-6 absolute plus 1e-5 relative for FP32. BF16 uses 2e-4 absolute or two
BF16 ULP. Candle requires zero state after reset and exact replay of its
first full prefill. Build with the pinned offline CPU toolchain, set
`CANDLE_QWEN4_GDN_PROBE` to the packet directory, and select the opt-in test.

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_gdn_layer0_probe --lib -- --ignored --nocapture
```

For the resource receipt, use the separately built test binary and the
[bounded Windows runner](D:/Compact_Evidence/candle/runs/qwen4-real-gdn-preflight-20261204/run-probe-runtime.ps1).
The Candle inference Job cap is 1 GiB. The pinned Python reference has a
separate 2 GiB proposal, verified with its control replay. The report keeps
weight and logical state bytes distinct from the workspace budget and the
measured Job peak. The optional `control` subcommand generates the synthetic
geometry witness without real shard inputs.

For the released BF16 QKV profile, keep the FP32 partial-sum reduction
before the final BF16 cast. The observed x64 reference used the pinned
[oneDNN matmul implementation](https://github.com/uxlfoundation/oneDNN/blob/8d263e693366ef8db40acc569cc7d8edf644556d/src/cpu/x64/matmul/brgemm_matmul_utils.cpp).
The Candle path covers the observed full prefill and one-row decode orders.
The model-free rounding test distinguishes the two reductions with the
same operands.

## CPU selected attention and tiny text graph

Use the same pinned Transformers model and cache utilities as the QSA
exporter. Selected attention compares Candle's gathered values with the
reference's additive-mask eager attention. The complete model oracle uses
the pinned decoder operations and synthetic weights. It preserves FP32
inverse rotary frequencies before producing FP32 or BF16 cosine and sine.

```text
python -B tools/qwen4/attention_oracle.py --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py> --output <attention-replay.json>
python -B tools/qwen4/model_oracle.py --source <modeling_qwen4_moe.py> --cache-source <cache_utils.py> --output <model-replay.json> --checkpoint-dir <fresh-synthetic-checkpoint-dir>
```

Compare outputs byte-for-byte with the matching goldens in
`tests/fixtures/qwen4`. Set `CANDLE_QWEN4_TINY_CHECKPOINT` to the generated
directory containing `config.json`, both precision weight files and
`ple.safetensors`. Set the tokenizer variables below. The command runs the
asset-backed Rust tokenizer case and prints both synthetic greedy sequences.

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4 --lib -- --include-ignored --nocapture
```

The [compact run receipt](D:/Compact_Evidence/candle/runs/qwen4-tiny-cpu-20261204/summary.json)
pins the toolchain, reference environment, checkpoint inputs and terminal results.

## One packed branch in the tiny CPU text graph

`Model::load_with_q8_shared` takes an admitted `q8::CpuSlice`, which owns the
packed layer index, router and shared down weight. Omit that layer's router
and shared down tensors from the BF16 checkpoint. PLE placement and integer
constants must match the model config.

The model-free fixture generates paired checkpoints and uses one packed
layer. It verifies native dispatch, compares logits with BF16 and replays
the same chunks after reset.

```text
cargo test --locked --offline -j 2 -p candle-transformers qwen4_tiny_text_packed_shared_prefill_decode_and_reset --lib -- --nocapture
```

## CPU tokenizer fixture

[The separate tokenizer lock](tokenizer.lock.json) pins the 4,827,458-byte
`tiktoken.model` at the same checkpoint revision as the metadata intake.
The size and SHA-256 match the publisher's Git LFS pointer. The metadata audit
keeps its original source lock and replay contract.

Use Python 3.13 with `tiktoken==0.12.0`, `tokenizers==0.22.2` and
`transformers==5.5.4` in an isolated environment. The reference loader
checks the vocabulary, publisher source files and config digests before
executing the two local publisher modules.

```text
python -B tools/qwen4/tokenizer_oracle.py fetch-vocab --output <tiktoken.model>
python -B tools/qwen4/tokenizer_oracle.py generate --input-dir <metadata-inputs> --vocab <tiktoken.model> --output <replay.json>
python -B tools/qwen4/tokenizer_oracle.py encode --input-dir <metadata-inputs> --vocab <tiktoken.model> --prompt <prompt.json>
```

Only `fetch-vocab` needs network for a missing vocabulary. A prompt JSON has
`messages` and optional `tools`, `add_generation_prompt`, `enable_thinking`,
`reasoning_effort` and `preserve_thinking`. The command returns `input_ids`
for one unpadded text conversation. The public tokenizer defaults the
generation prompt on. The lower-level encoder defaults it off, so the
segment replay supplies that option explicitly.

Compare regenerated output with `tests/fixtures/qwen4/tokenizer-golden.json`.
Set `CANDLE_QWEN4_TOKENIZER_INPUTS` to the metadata input root and
`CANDLE_QWEN4_TOKENIZER_VOCAB` to the local vocabulary to run the asset-backed
tests with `python -B -m unittest discover -s tools/qwen4 -p "test_*.py"`.
Those tests refuse outgoing socket connections during replay. The same
variables enable the Rust test that checks all ten frozen prompt sequences,
including the 36-ID publisher witness.

---
AI-edited: 2026-12-16T04:17:28-05:00 | agent=Codex/root | task=work | change=attribute device routing, tiled IQ and Q8 KV controls
