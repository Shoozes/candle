# LFM2-MoE overlay

This independent capability owns native and GGUF MoE support. Historical
release inventories, D1 proof and consumer pins remain unchanged.

## Owned additions

- `candle-kernels/src/quantized.cu`
- `candle-kernels/src/reduce.cu`
- `candle-examples/examples/lfm2-moe/README.md`
- `candle-examples/examples/lfm2-moe/main.rs`
- `candle-transformers/src/models/lfm2_moe/config.rs`
- `candle-transformers/src/models/lfm2_moe/mod.rs`
- `candle-transformers/src/models/lfm2_moe/model.rs`
- `candle-transformers/src/models/lfm2_moe/routing.rs`
- `candle-transformers/src/models/lfm2_moe/tests.rs`
- `candle-transformers/src/models/quantized_lfm2/mixer.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/cpu.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/cpu_attention.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/cuda.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/cuda_attention.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/metadata.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/mod.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/model.rs`
- `candle-transformers/src/models/quantized_lfm2_moe/tests.rs`
- `docs/lfm2-moe/DECISIONS.md`
- `docs/lfm2-moe/HISTORY.md`
- `docs/lfm2-moe/MOD_MANIFEST.md`
- `docs/lfm2-moe/QUALIFICATION.md`
- `docs/lfm2-moe/q2-cpu-profile.json`
- `docs/lfm2-moe/SOURCES.md`
- `docs/lfm2-moe/STATUS.md`
- `docs/lfm2-moe/TODO.md`
- `docs/lfm2-moe/source-lock.json`
- `tests/fixtures/lfm2_moe_tiny/README.md`
- `tests/fixtures/lfm2_moe_tiny/manifest.json`
- `tests/fixtures/lfm2_moe_tiny/native.json`
- `tests/fixtures/lfm2_moe_tiny/native.safetensors`
- `tests/fixtures/lfm2_moe_tiny/qualification_inputs.json`
- `tests/fixtures/lfm2_moe_tiny/quantized.json`
- `tests/fixtures/lfm2_moe_tiny/quantized.safetensors`
- `tests/fixtures/lfm2_moe_tiny/tokenizer_reference.json`
- `tools/lfm2_moe/CMakeLists.txt`
- `tools/lfm2_moe/compare_probes.py`
- `tools/lfm2_moe/export_fixture.py`
- `tools/lfm2_moe/export_tokenizer_fixture.py`
- `tools/lfm2_moe/llama_probe.cpp`
- `tools/lfm2_moe/prepare_packet.py`
- `tools/lfm2_moe/prepare_qualification.py`
- `tools/lfm2_moe/q2_cpu.py`
- `tools/lfm2_moe/q2_cuda.py`
- `tools/lfm2_moe/q2_cuda_build_owner.patch`
- `tools/lfm2_moe/test_compare_probes.py`
- `tools/lfm2_moe/test_prepare_packet.py`
- `tools/lfm2_moe/test_q2_cpu.py`
- `tools/lfm2_moe/test_q2_cuda.py`
- `tools/lfm2_moe/test_verify_q2_cuda_build.py`
- `tools/lfm2_moe/verify_q2_cuda_build.py`
- `tools/lfm2_moe/verify_tokenizer.py`

## Shared hunk ownership

- `candle-core/src/quantized/cuda.rs`
- `candle-core/src/quantized/mod.rs`
- `candle-core/src/quantized/fast_mmq.rs`
- `candle-core/src/quantized/fast_mmvq.rs`
- `candle-kernels/src/ffi.rs`
- `candle-kernels/src/mmvq_gguf.cu`
- `candle-kernels/src/mmq_gguf/mmq_quantize.cu`
- `Cargo.lock`
- `candle-transformers/Cargo.toml`
- `.gitignore`
- `.gitattributes`
- `candle-transformers/src/models/lfm2/layers.rs`
- `candle-transformers/src/models/quantized_lfm2.rs`
- `candle-transformers/src/models/quantized_lfm2/lora.rs`
- `candle-transformers/src/models/quantized_lfm2/shortconv.rs`
- `candle-transformers/src/quantized_nn.rs`
- `candle-transformers/src/models/mod.rs`
- `docs/FORK_OVERLAYS.md`
- `docs/lfm2-vl/STATUS.md`
- `docs/lfm2-vl/TODO.md`
- `docs/lfm2-vl/DECISIONS.md`
- `scripts/verify-fork-overlays.sh`
- `scripts/tests/test-verify-fork-overlays.sh`
- `summary_bank.json`

Shared paths carry the model registry, byte-stable fixtures, crate-private
mixer callbacks and read-only norm parameters, and the direct dependency
edge to the workspace-pinned `half` package for packed CPU weight scales.
MoE owns the CPU ordered ShortConv dispatch and +0 seed. LFM2-VL owns the
shared causal helper and its CUDA path.
MoE owns the Q4_K CUDA matrix-matrix activation sum correction, including
the fallback Q8_1 regression and the fast MMQ DS4 launcher and dispatch.
It also owns the explicit Q8_K projection used by its Q4_K ShortConv
and dense gate/up paths and by dense Q6_K down.
MoE also owns the packed CUDA Q8_0 ShortConv input projection and
its batched CPU-order reduction and activation-byte regression.

---
AI-edited: 2026-11-12 | agent=Codex/root | task=lfm2-moe-review | change=register the qualification packet inventory regression test
AI-edited: 2026-11-17 | agent=Codex/root | task=moe-cuda-shortconv | change=bind the crossed replay and Q4_K activation sum correction
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-shortconv-publish | change=publish the scoped CUDA repair and exact packet preparation
