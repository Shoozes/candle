# Qwen3.5 Sources

| Source | Revision and file | Use | License |
| --- | --- | --- | --- |
| llama.cpp / ggml | `b49650adb31f2e49a0d76113aeb1792134fd8413`, `src/models/qwen35.cpp`, `src/models/delta-net-base.cpp`, `conversion/qwen.py`, `ggml/src/ggml-cpu/vec.h`, `ggml/src/ggml-cpu/vec.cpp`, `ggml/src/ggml-cpu/simd-mappings.h`, `ggml/src/ggml-cpu/ops.cpp` | Pinned graph, recurrent and attention arithmetic, GGUF conversion layout, and adapted Zen4 F32 exponential arithmetic | MIT; copyright (c) 2023-2026 The ggml authors |
| EdgeSymbio | `37d475efa873841cd31751a29b3e29d7804197fa`, `docs/dev/handoffs/2026-09-30-candle-qwen35-compatibility.md`, `tests/fixtures/candle-qwen35-codename-b-reference.v1.json` | Owner-provided artifact identity, resource envelope, and first CPU black-box trace | Internal fixture and handoff |
| Local retained Edge evidence | `runtime-data/proofs/candle-qwen35-20260930` at the pinned Edge checkout | Independently retained GGUF tensor inventory and reference execution receipts; see `STATUS.md` for hashes | Internal evidence |
| Published GGUF replacement | `mradermacher/Darkidol-Ballad-4B-GGUF` at immutable revision `0fc1207385c1655f27e2bb93c72115ee8ac12369`, file `Darkidol-Ballad-4B.Q8_0.gguf`, 4,482,403,200 bytes, LFS SHA-256 `fd6dcc1ea357b483ae2517b482bf328181e5b371b65661c734aa133407ae2572` | Owner-approved local reacquisition of the exact bytes for CPU parity | Apache-2.0 metadata |
| Qwen3.8-27B text GGUF | `qtum/Qwen3.8-27B-GGUF` at `43b96c5f2827ac714f5ef9deb8f26d7cca7b283d`, `Qwen3.8-27B-Q4_K_M.gguf`, 17,743,780,512 bytes, SHA-256 `770b1b9c876ef68c8feb267156598fe185a6fb413d132eb2c459715dd99dc63c` | Windows CPU and RTX 4090 text qualification | Apache-2.0 metadata |
| llama.cpp / ggml b11765 | `9df0b73c7`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-quants.c` | Windows CPU reference, Q8_K rounding, Q6_K zero-point grouping, and the Q4_K x86 single-row fold reproduced on CUDA | MIT; copyright (c) 2023-2026 The ggml authors |
| Matching vision projector | `qtum/Qwen3.8-27B-GGUF` at `7af3b8fef254c9246345e0aa6dfc5ea8b5c45f02`, `mmproj-Qwen3.8-27B-BF16.gguf`, 931,146,016 bytes, SHA-256 `bc4a8f1068b94f98229608641de79983fc31993888bdb8a98b2cfaec0f79f3b0` | GGUF `qwen3vl_merger` companion for the identical pinned Q4_K_M backbone | Apache-2.0 metadata |
| Qwen model and processor configuration | `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, `config.json`, `preprocessor_config.json` | Vision layout, pixel normalization and text-side interleaved RoPE | Apache-2.0 metadata |
| Qwen tokenizer and chat template | Same Qwen revision, `tokenizer.json` SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`, `chat_template.jinja` SHA-256 `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | Offline single-turn generation with the original user and vision control tokens | Apache-2.0 metadata |
| llama.cpp vision reference | `9df0b73c707900b7277a46b5ae52ff7e7e567d13`, `tools/mtmd/models/qwen3vl.cpp`, `tools/mtmd/mtmd-helper.cpp`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/vec.h`, `ggml/src/ggml-cpu/llamafile/sgemm.cpp` | CPU oracle, image positions, and reference precision and reduction order | MIT; copyright (c) 2023-2026 The ggml authors |

The image-file path uses the patch-aligned size calculation in
llama.cpp b11765 `tools/mtmd/mtmd-image.cpp` and `clip.cpp` with a 64-row cap,
and the shared [Pillow 11.3 RGB bicubic](../lfm2-vl/licenses/PILLOW_LICENSE.txt)
resizer already used by d1.

The replacement file's published revision and LFS identity are verified. The
originally deleted local file's download history is unknown; identical SHA-256
proves byte identity, not its original acquisition provenance. The scalar
exponential in `cpu.rs` adapts the pinned ggml Zen4 polynomial and operation
order. The scoped x86 Q6_K path follows the pinned b11765 accumulation order.

The adapted ggml arithmetic is covered by this MIT notice: Copyright (c)
2023-2026 The ggml authors. Permission is hereby granted, free of charge, to
any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following
conditions: The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software. THE SOFTWARE
IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR
A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
