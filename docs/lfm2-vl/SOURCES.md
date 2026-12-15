# LFM2.5-VL Sources

## Shared CUDA crate provenance

[Qwen4 source details](../qwen4/SOURCES.md#qwen4-hybrid-cuda-provenance)
record the MIT references for `candle-kernels/src/qwen4.cu` and its headers.
They include ggml-org/llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
(`ggml/src/ggml-cuda/mmvq.cu` and `vecdotq.cuh`) and EricLBuehler/mistral.rs
`3de766de0d2742f8362eef532d76f2be354bf9aa`
(`mistralrs-core/src/cuda/qwen4_exp.cu` and `mistralrs-core/src/gguf/qwen4exp.rs`).
The Qwen4 overlay owns this code and its verification.

## October 9 upstream CPU and normalization integration

- Repository: `huggingface/candle`; license: MIT OR Apache-2.0, retaining the
  repository license files and existing source attribution.
- Pinned revision: `c68b24997319b8d76e5a4e775dab197c7f26322a`.
- Integrated source: `candle-core/src/quantized/k_quants.rs` and quantized
  tests (generic 16-row prefill); `candle-nn/src/layer_norm.rs` and its tests
  (normalization lookup fix at `5ba5d5b468b5b1df40e82dd3d556987bedeea041`).
- Adaptation: scoped generic scheduler choice and checked Result errors replace
  panic/unchecked buffer boundaries. Original dot arithmetic and attribution
  remain. Norm implementation matches the pinned upstream byte identity.
- Proof boundary: deterministic component tests and timings, not production
  checkpoint or model-oracle parity. See `UPSTREAM_SYNC.md` for current evidence.

## Lock Boundary

The source lock was taken at `2026-08-10T02:56:01Z`, extended with official
GGUF-header evidence at `2026-08-10T10:57:28Z`, and extended with the pinned
3B/GGUF identities on `2026-08-21`. Every moving branch or model `main`
reference below is resolved to an immutable commit. Production tensor payloads
and complete GGUF files were not downloaded.

The two previously inspected official safetensors files and two official 450M
MMProj GGUF files were inspected only through the bounded header ranges
documented in `TENSOR_MAP.md`. The 3B native and official 3B-GGUF entries add
immutable file identities and config/header inventory facts without retaining
production tensor payload bytes.

The machine-readable inventory is `tools/lfm2_vl/reference-lock.json`. It is the authority for exact paths and URLs; this document records the reasoning and adaptation boundary.

## Authority Order

| Rank | Authority | Use |
| --- | --- | --- |
| 1 | Pinned Transformers source plus pinned LiquidAI configs, processor, tokenizer, and safetensors headers | Numerical behavior, checkpoint dimensions, native names, prompt/image processing, and fixture generation |
| 2 | Pinned mistral.rs source | Candle-based Rust donor for narrowly ported model and processor logic |
| 3 | Pinned llama.cpp source and merged fix history | GGUF names/metadata, mmproj conversion, and independent parity cases |
| 4 | Pinned MLX-VLM and Transformers.js source | Independent shape, crop-order, processor, and browser-runtime cross-checks |
| 5 | Candle `0.11.0` source | Integration patterns and the implementation baseline, not the LFM2.5-VL numerical oracle |

When authorities disagree, the pinned official checkpoint files and Transformers behavior win. Secondary sources remain useful regression witnesses but cannot override the official config or processor.

## Hugging Face Transformers

- Repository: `huggingface/transformers`
- Revision: `fd12552d770f745fdbe41031ff4daa688f5ed57e`
- Authority: primary numerical oracle
- License: Apache-2.0
- Adaptation: reference-only by project policy; generate fixtures from it, but do not port Python implementation text into Candle

| Area | Pinned path | Purpose |
| --- | --- | --- |
| LFM2 | [`configuration_lfm2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2/configuration_lfm2.py) | Config defaults and normalization fields |
| LFM2 | [`modular_lfm2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2/modular_lfm2.py) | Authored modular model definition |
| LFM2 | [`modeling_lfm2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2/modeling_lfm2.py) | Generated runtime graph and native tensor attributes |
| LFM2-VL | [`configuration_lfm2_vl.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2_vl/configuration_lfm2_vl.py) | Composite config and checkpoint defaults |
| LFM2-VL | [`modular_lfm2_vl.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2_vl/modular_lfm2_vl.py) | Projector, pixel-unshuffle, feature selection, and placeholder replacement |
| LFM2-VL | [`modeling_lfm2_vl.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2_vl/modeling_lfm2_vl.py) | Generated runtime model |
| LFM2-VL | [`processing_lfm2_vl.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2_vl/processing_lfm2_vl.py) | Prompt expansion and processor composition |
| LFM2-VL | [`image_processing_lfm2_vl.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/lfm2_vl/image_processing_lfm2_vl.py) | Checkpoint-selected unified TorchVision processor; checkpoint configs retain the legacy `Lfm2VlImageProcessorFast` compatibility name |
| SigLIP2 | [`configuration_siglip2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/siglip2/configuration_siglip2.py) | Vision config |
| SigLIP2 | [`modular_siglip2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/siglip2/modular_siglip2.py) | Authored SigLIP2 implementation |
| SigLIP2 | [`modeling_siglip2.py`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/src/transformers/models/siglip2/modeling_siglip2.py) | Packed patch embedding, positional interpolation, masks, encoder, and post-norm |

Pinned license: [`LICENSE`](https://github.com/huggingface/transformers/blob/fd12552d770f745fdbe41031ff4daa688f5ed57e/LICENSE).

## LiquidAI Checkpoints

Both model repositories identify their artifacts as LFM Open License v1.0. They are official config/tokenizer/processor authorities and reference inputs, not source-code donors. Full license handling is recorded in `LICENSE_NOTES.md`.

| Model | Immutable revision | Present small files | Absent expected file |
| --- | --- | --- | --- |
| `LiquidAI/LFM2.5-VL-450M` | [`fc6221ca597f3315e4f82fc2df606783267b34ba`](https://huggingface.co/LiquidAI/LFM2.5-VL-450M/tree/fc6221ca597f3315e4f82fc2df606783267b34ba) | `config.json`, `processor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `LICENSE` | `special_tokens_map.json` |
| `LiquidAI/LFM2.5-VL-1.6B` | [`919fde3d022e3f90a4716006f993938ee8c2eb97`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/tree/919fde3d022e3f90a4716006f993938ee8c2eb97) | `config.json`, `processor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `LICENSE` | `special_tokens_map.json` |
| `LiquidAI/LFM2.5-VL-3B` | [`5a414ead75d45db003906d06fb62bd5b6846cec0`](https://huggingface.co/LiquidAI/LFM2.5-VL-3B/tree/5a414ead75d45db003906d06fb62bd5b6846cec0) | `config.json`, `processor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `LICENSE`, `model.safetensors` | No model-provided `.py` file; `auto_map` is empty and `trust_remote_code` is disabled for this exact snapshot |

There is no separate tokenizer model or vocabulary file in either pinned tree. Direct immutable URLs for every present file are in `reference-lock.json`.

The official text-GGUF and direct-MMProj authority is `LiquidAI/LFM2.5-VL-450M-GGUF` at immutable revision [`166cd80bbe157dc86d65f964eb8cc6a2cede62ca`](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF/tree/166cd80bbe157dc86d65f964eb8cc6a2cede62ca). Exactly bytes `0-12735` were retained temporarily for each MMProj header; the parsed tensor-data offset is byte `12736`, so the retained evidence contains zero tensor payload bytes.

| File | Declared bytes | Header-prefix SHA-256 | Dtype counts |
| --- | ---: | --- | --- |
| `mmproj-LFM2.5-VL-450m-F16.gguf` | 189,126,080 | `338099d49dd803963c9496cfbba56ab46a425ca7895c5edf59010337ae4436ac` | F16 75; F32 126 |
| `mmproj-LFM2.5-VL-450m-Q8_0.gguf` | 102,815,168 | `7a4f0f1e168d52b70a03f2773f0f20b9f65d1692f8e973aa0cf9ecee25e43d1c` | Q8_0 74; F32 127 |

Both headers are GGUF v3 with 32 metadata records, 201 tensor records, tensor-name-set SHA-256 `45e3f6cf0b51dc9f5e458b8af3375d368cc59daff70b79e2938c7490a94df828`, and 32-byte alignment. Exact metadata, absent preprocessing keys, shapes, and URLs are machine-locked in `reference-lock.json`.

The native 3B proof also locks the official direct-GGUF repository
`LiquidAI/LFM2.5-VL-3B-GGUF` at immutable revision
[`3e0e828198e2abb75a957ad823f5d691c13f0f28`](https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/tree/3e0e828198e2abb75a957ad823f5d691c13f0f28). Its exact full-file identities are
machine-locked and no payload is retained in this repository:

| File | Declared bytes | Full-file SHA-256 | Role |
| --- | ---: | --- | --- |
| `LFM2.5-VL-3B-Q4_K_M.gguf` | 1,674,454,240 | `83c18dfba02c75769cdd63f73e37c343400e82d434ff1b14bcc1cb02fcf2f5f2` | Official quantized text |
| `mmproj-LFM2.5-VL-3B-F16.gguf` | 853,993,088 | `6f912eb9fcef619b31c9afff7662a222da9ce6db89327eb465dbafd2fb6a2d7c` | Dense/dequantized comparison lane |
| `mmproj-LFM2.5-VL-3B-Q8_0.gguf` | 583,109,120 | `8ba27050dc88737db66b856d3b74e0e6cf54bee35fa4d9d9808f69ee556bbd43` | Direct native-Q8 comparison lane |
| `LICENSE` | 10,574 | `30adf9d6478191fb87f2424f63ba0728598335aaf99cd2848ef17e8e545fe94b` | License text |

These artifacts are proof inputs only. The direct-GGUF comparison must use the
same text GGUF, tokenizer, processor policy, prompt, image, and decode settings
for dense and Q8 runs; the Q8 receipt must report a positive retained Q8 tensor
count and `q8_0-native` execution rather than silent dequantization.

The same immutable revision contains the official `LFM2.5-VL-450M-Q4_0.gguf` text artifact. The pre-existing local regular blob is 219,311,264 bytes with full-file SHA-256 `6d2757dd0f0b98aea7dc90477bb5b3a0df1089be85ef92943f8cecb05121ccbf`. Its bounded inspection hashes exactly bytes `0-2388127`: header-prefix SHA-256 `bdb33b992b136a77b4d807b84319a7daa43ebac15144e6336c0d9b9ef1e8ed2e`, 39 metadata records, 148 tensors, and zero tensor payload bytes read by the inspector. Sequential full-file hashing decoded no tensor and confirmed that physical size equals the declared tensor extent. Exact architecture, tokenizer, chat-template, tensor-name, and dtype facts are machine-locked in `reference-lock.json`.

## mistral.rs

- Repository: `EricLBuehler/mistral.rs`
- Revision: `8010b6a0578e416120b590ed72fd46ed5f24ee85`
- Authority: primary Rust donor, subordinate to Transformers numerics
- License: MIT, copyright Eric Buehler
- Adaptation: narrow direct adaptation is permitted with explicit file/commit provenance and retained MIT notice; do not import mistral.rs pipeline, loader, cache, SDPA, device-map, or quantization abstractions

| Pinned path | Purpose |
| --- | --- |
| [`mistralrs-core/src/models/lfm2.rs`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/mistralrs-core/src/models/lfm2.rs) | Correct LFM2 FFN normalization and embedding-driven text path |
| [`mistralrs-core/src/vision_models/lfm2_vl/config.rs`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/mistralrs-core/src/vision_models/lfm2_vl/config.rs) | Rust config normalization |
| [`mistralrs-core/src/vision_models/lfm2_vl/mod.rs`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/mistralrs-core/src/vision_models/lfm2_vl/mod.rs) | Projector, pixel unshuffle, and multimodal composition |
| [`mistralrs-core/src/vision_models/lfm2_vl/vision.rs`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/mistralrs-core/src/vision_models/lfm2_vl/vision.rs) | Candle-based SigLIP2 NaFlex vision implementation |
| [`mistralrs-core/src/vision_models/lfm2_vl/inputs_processor.rs`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/mistralrs-core/src/vision_models/lfm2_vl/inputs_processor.rs) | Dynamic tiling, prompt markers, and packed processor flow |

Pinned license: [`LICENSE`](https://github.com/EricLBuehler/mistral.rs/blob/8010b6a0578e416120b590ed72fd46ed5f24ee85/LICENSE).

## llama.cpp

- Repository: `ggml-org/llama.cpp`
- Current revision: `74ce15741b420b8d6f12e720398458b576c51c2c`
- Authority: GGUF namespace/conversion authority and independent parity witness
- License: MIT, copyright the ggml authors
- Adaptation: reference-only unless a future file explicitly records a narrow MIT-derived port; never substitute llama.cpp behavior for a conflicting official processor result

| Pinned path | Purpose |
| --- | --- |
| [`conversion/lfm2.py`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/conversion/lfm2.py) | LFM2 text and LFM2-VL mmproj conversion, scale metadata, and patch-weight reshape |
| [`gguf-py/gguf/constants.py`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/gguf-py/gguf/constants.py) | GGUF metadata and tensor names |
| [`gguf-py/gguf/tensor_mapping.py`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/gguf-py/gguf/tensor_mapping.py) | Hugging Face-to-GGUF tensor aliases |
| [`src/models/lfm2.cpp`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/src/models/lfm2.cpp) | Independent LFM2 text runtime |
| [`tools/mtmd/clip.cpp`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/tools/mtmd/clip.cpp) | mmproj metadata loading and shared graph/preprocessor plumbing |
| [`tools/mtmd/clip-model.h`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/tools/mtmd/clip-model.h) | Projector and preprocessing parameter structures |
| [`tools/mtmd/models/siglip.cpp`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/tools/mtmd/models/siglip.cpp) | SigLIP/LFM2 position resize, pixel unshuffle, and projector graph |
| [`tools/mtmd/mtmd.cpp`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/tools/mtmd/mtmd.cpp) | LFM2 media-marker and image-position token handling |
| [`tools/mtmd/mtmd-image.cpp`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/tools/mtmd/mtmd-image.cpp) | Current LFM2 tiling and thumbnail preprocessing |

Pinned license: [`LICENSE`](https://github.com/ggml-org/llama.cpp/blob/74ce15741b420b8d6f12e720398458b576c51c2c/LICENSE).

Historical behavior locks:

| Role | Pull request | Immutable merged revision | Status at lock |
| --- | --- | --- | --- |
| Initial LFM2-VL support | [#15347](https://github.com/ggml-org/llama.cpp/pull/15347) | `65349f26f2299e06477ec8e85e46243046801358` | Merged |
| Smart resize, media wrappers, and antialiased positional interpolation parity | [#17577](https://github.com/ggml-org/llama.cpp/pull/17577) | `2ba719519d950c5a62c00cdb8b119cc0914c1fa3` | Merged |
| LFM2.5-VL tiling | [#19454](https://github.com/ggml-org/llama.cpp/pull/19454) | `262364e31d1da43596fe84244fba44e94a0de64e` | Merged |
| Read tiling parameters from GGUF metadata | [#25524](https://github.com/ggml-org/llama.cpp/pull/25524) | Head `e9d636c46df330e0372087d953b249c337898792` | Open and unmerged; not an authority |

The associated parity investigation is [issue #17290](https://github.com/ggml-org/llama.cpp/issues/17290). It is retained as a regression narrative, not as executable truth.

## Secondary Implementations

### MLX-VLM

- Repository: `Blaizzy/mlx-vlm`
- Revision: `ffd7aeff0bd213c31534a969e0003d49451eef39`
- Authority: secondary implementation cross-check
- License: MIT, copyright Prince Canuma
- Adaptation: reference-only
- Pinned paths: [`config.py`](https://github.com/Blaizzy/mlx-vlm/blob/ffd7aeff0bd213c31534a969e0003d49451eef39/mlx_vlm/models/lfm2_vl/config.py), [`language.py`](https://github.com/Blaizzy/mlx-vlm/blob/ffd7aeff0bd213c31534a969e0003d49451eef39/mlx_vlm/models/lfm2_vl/language.py), [`lfm2_vl.py`](https://github.com/Blaizzy/mlx-vlm/blob/ffd7aeff0bd213c31534a969e0003d49451eef39/mlx_vlm/models/lfm2_vl/lfm2_vl.py), [`processing_lfm2_vl.py`](https://github.com/Blaizzy/mlx-vlm/blob/ffd7aeff0bd213c31534a969e0003d49451eef39/mlx_vlm/models/lfm2_vl/processing_lfm2_vl.py), and [`vision.py`](https://github.com/Blaizzy/mlx-vlm/blob/ffd7aeff0bd213c31534a969e0003d49451eef39/mlx_vlm/models/lfm2_vl/vision.py)
- Relevant merged fixes: [#1162](https://github.com/Blaizzy/mlx-vlm/pull/1162) at `8113973482620b67f8b553196fa26ac18a07dea8`; [#1190](https://github.com/Blaizzy/mlx-vlm/pull/1190) at `3d0db8db79ba7fd19726ac379dda475bcbccfbe3`

### Transformers.js

- Repository: `huggingface/transformers.js`
- Revision: `353007be131c2e44d16d46ba49b9a56f2955dfd8`
- Authority: secondary browser-runtime cross-check
- License: Apache-2.0
- Adaptation: reference-only
- Pinned paths: [`modeling_lfm2.js`](https://github.com/huggingface/transformers.js/blob/353007be131c2e44d16d46ba49b9a56f2955dfd8/packages/transformers/src/models/lfm2/modeling_lfm2.js), [`modeling_lfm2_vl.js`](https://github.com/huggingface/transformers.js/blob/353007be131c2e44d16d46ba49b9a56f2955dfd8/packages/transformers/src/models/lfm2_vl/modeling_lfm2_vl.js), [`processing_lfm2_vl.js`](https://github.com/huggingface/transformers.js/blob/353007be131c2e44d16d46ba49b9a56f2955dfd8/packages/transformers/src/models/lfm2_vl/processing_lfm2_vl.js), [`image_processing_lfm2_vl.js`](https://github.com/huggingface/transformers.js/blob/353007be131c2e44d16d46ba49b9a56f2955dfd8/packages/transformers/src/models/lfm2_vl/image_processing_lfm2_vl.js), and their pinned tests listed in `reference-lock.json`

## Candle Integration References

All are locked by the Candle baseline commit `31f35b147389700ed2a178ee66a91c3cc25cc80d`:

- `candle-transformers/src/models/lfm2.rs`: dense text baseline and known FFN-width defect.
- `candle-transformers/src/models/quantized_lfm2.rs`: GGUF text loader and cache baseline.
- `candle-transformers/src/models/qwen3_vl/`: image-placeholder replacement and `forward_embeds` pattern.
- `candle-transformers/src/models/paligemma.rs`: simpler multimodal constructor pattern.
- `candle-transformers/src/models/siglip.rs`: fixed-grid vision baseline, not a SigLIP2 NaFlex implementation.

## Diffusers SDXL Added-Conditioning Reference

- Repository: `huggingface/diffusers`
- Tag: `v0.39.0`
- Immutable revision: `a3608b512ed7248499a44c61d954965ed9bdae4d`
- License: Apache-2.0
- Authority: official SDXL `text_time` tensor-flow reference for the
  SnapFlash-derived Candle overlay; it does not supersede the LFM2-VL source
  order above
- Adaptation: fresh Candle-native implementation; no source block copied

| Pinned path | Git blob | Purpose |
| --- | --- | --- |
| `src/diffusers/models/unets/unet_2d_condition.py` | `af44f0e9d2cb003ba01bbe8f11a7988c30573359` | `text_time` selection, flattened F32 time-ID projection, pooled-text concatenation, cast to the model embedding dtype before the learned MLP, and addition to the base timestep embedding |
| `src/diffusers/models/embeddings.py` | `888ae58100ee8b92f111de7ff6ac72a2d81d97e8` | `Timesteps` and two-linear SiLU `TimestepEmbedding` behavior |

Only these bounded source blobs and the license header were read. No model,
checkpoint, generated tensor, CUDA runtime, or Python package was downloaded
or executed for INT-5B or its lower-precision cast-order follow-up.

## Locked Conflicts and Gaps

- Both official configs state `max_position_embeddings: 128000`; the model cards advertise a 32,768-token context. The config value is the implementation input; production-context policy remains unresolved.
- `tie_word_embeddings` is absent from both checkpoint JSON files. Transformers defaults it to `true`, declares the tie, and both safetensors headers omit `lm_head.weight`; the effective tied behavior is source-and-header confirmed rather than checkpoint-explicit.
- The checkpoint files override generic Transformers projector defaults: hidden size `2048`, no projector LayerNorm, and EOS ID `7`.
- Only image placeholder ID `396` is explicit in `config.json`. The numeric IDs of image wrapper and tile-marker strings remain a tokenizer-harness output, not a source-lock assumption.
- llama.cpp PR #25524 was open and unmerged at the lock. Official `processor_config.json` values remain authoritative for min/max tiles and tile size.
- The official F16 and Q8_0 headers resolve physical GGUF orientation: Candle presents non-patch matrices directly in `[out, in]`; only `v.patch_embd.weight` needs the converter-defined inverse from `[V,3,16,16]` to packed `[V,768]`.
- The official headers omit `clip.vision.preproc_min_tiles`, `clip.vision.preproc_max_tiles`, and `clip.vision.preproc_image_size`; pinned official `processor_config.json` values and architecture defaults remain authoritative unless an explicit processor document overrides them.


## LiquidAI d1 System One policy

The reusable decision policy is reference-only, freshly implemented in Candle.
`LiquidAI/d1-3B` at `051bcc464b01b9f92942b364d9586b0ef5912432` pins
`api.py`, `prompt.py`, `runner.py`, `modeling_d1.py` and `config.json`.
Its D1Model subclasses the existing LFM2-VL model with tied embeddings; it adds
no learned decision head. The exact tokenizer, processor and chat template use
that same revision. The retained Q8 model/projector come from
`LiquidAI/d1-3B-GGUF` at `bb1e436ea78eb96a3f1acb6da865f70c2fbeb563`.
Exact file identities and pre-measurement bounds are in
`tools/lfm2_vl/d1/reference-lock.json`. The LFM Open License remains the artifact
license; no production weights are committed or downloaded by this batch.

Prompt/alias goldens execute only the hash-verified official Python policy,
using tokenizers 0.22.2; no remote model code or model forward is executed by the
exporter or offline verifier. Full model parity continues to use the existing
pinned Transformers authority and requires its actual reference environment.

The image pre-cap contract references Pillow 11.3 `Resample.c`, repository
`python-pillow/Pillow`, commit `89f1f4626a2aaf5f3d5ca6437f41def2998fbe09`.
The Candle-native RGB implementation uses its bicubic coefficients, support and
per-pass byte rounding. Copyright/license notices are retained in
`licenses/PILLOW_LICENSE.txt` (MIT-CMU). The original Pillow 12.3.0 byte fixtures
were replayed exactly under the locked Pillow 11.3.0 environment.

D1's subsequent processor resize uses TorchVision v2 native uint8 bicubic,
not its v1 F32 convenience path. The numerical reference is PyTorch 2.8.0 at
`a1cb3cc05d46d198467bebbb6e8fba50a325d4e7`, files
`aten/src/ATen/native/cpu/UpSampleKernel.cpp` and
`aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h`; TorchVision 0.23.0 is
`824e8c8726b65fd9d5abdc9702f81c2b0c4c0dc8`. File hashes are retained in the d1
reference lock. The small Candle-native integer implementation references its
F64 coefficient construction, signed fixed-point precision and per-pass byte
rounding; no SIMD source block was copied. PyTorch's BSD-style license is retained
in `licenses/TORCH_LICENSE.txt`. Fresh v2 goldens and all four retained study
processor tensors pass under the pinned environment. D1 numerical/quality claims
and source-bound receipts are limited to [D1.md](D1.md).

---
AI-edited: 2026-10-09 | agent=Codex/root | model=unknown | effort=unknown | task=upstream-cpu-options | change=integrated pinned upstream and verified scoped CPU execution
AI-edited: 2026-12-14 | agent=Codex/root | task=work | change=route shared CUDA crate provenance to the Qwen4 owner
