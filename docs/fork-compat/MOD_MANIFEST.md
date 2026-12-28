# Retained Upstream Compatibility Manifest

Live upstream baseline: `9c1fcffaf956fcfd629fdddc9fc25adefb95c052`.
These intentional differences retain our public API and tokenizer contract
after upstream removed ug and selected fancy-regex. This overlay is independent
of LFM2-VL, diffusion, and experimental GPT-OSS model ownership.

Retained ug 0.5 APIs include the public candle-ug crate, core ug feature,
UgIOp1, CUDA/Metal device compilation, error conversion, and backend wiring.
Core and examples retain onig; candle-vlm remains owned by LFM2-VL and uses
the same workspace tokenizer version/backend. No Metal execution claim is made.

Verified native CUDA compatibility build on this host:
`$env:CUDARC_CUDA_VERSION='13000'` with installed CUDA 13.3 libraries, then
`cargo test --locked --offline -j 2 -p candle-core --features cuda,ug --test custom_op_tests --no-run`.
Run the resulting binary through the existing bounded oracle wrapper. Normal
non-ug builds do not need the API-version override. See UPSTREAM_SYNC for the
failed detection/link alternatives and bounded runtime receipts.

The ZIP 9.1.3 parent requirement and NPZ/PyTorch filename adaptation are also owned
here; see [ZIP compatibility](ZIP_COMPATIBILITY.md). Local proof does not
qualify a consumer repin or unrelated GPT-OSS changes.

Compatible root-lock HTTP/TLS/certificate security patches are owned here;
see [dependency security](DEPENDENCY_SECURITY.md). These lock hunks do not
change model source, consumer pins or the frozen ZIP-only backport.

The ViT embeddings API reports a Candle error when positional interpolation is
requested. The fixed-size path used by ViT classification and TrOCR still uses
the checkpoint's learned position table.

SNAC rejects checkpoints that specify a rotary attention window before loading
weights. Checkpoints without `attn_window_size` retain the convolutional path.

The generic [Bonsai CPU formats](BONSAI_CPU.md) share the quantized matmul and
GGUF paths. Accelerator changes in this batch are dtype admission only.
The same format record owns the original Qwen3 packed embedding and tied-head
path, its miniature tests and the local CPU example entry point.

## Owned paths

Current inventory: 40 paths, with 25 fork-origin modifications and 15 additions
relative to the pinned upstream base. Shared paths retain their registered owners.

- `candle-core/src/quantized/cpu_matmul_mode.rs`
- `candle-core/src/quantized/k_quants.rs`
- `candle-core/src/quantized/mod.rs`
- `candle-core/src/quantized/low_bit.rs`
- `candle-core/src/quantized/ggml_file.rs`
- `candle-core/src/quantized/gguf_file.rs`
- `candle-core/src/quantized/cuda.rs`
- `candle-core/src/quantized/metal.rs`
- `candle-metal-kernels/src/kernels/quantized.rs`
- `candle-metal-kernels/src/kernels/quantized_moe.rs`
- `candle-core/tests/bonsai_cpu_tests.rs`
- `docs/fork-compat/BONSAI_CPU.md`
- `candle-transformers/src/models/quantized_qwen3.rs`
- `candle-transformers/src/models/quantized_qwen3/tests.rs`
- `candle-examples/examples/quantized-qwen3/main.rs`
- `candle-core/tests/cpu_quantized_matmul_tests.rs`
- `candle-core/tests/quantized_tests.rs`
- `docs/fork-compat/MOD_MANIFEST.md`
- `docs/fork-compat/ZIP_COMPATIBILITY.md`
- `docs/fork-compat/DEPENDENCY_SECURITY.md`
- `candle-core/src/npy.rs`
- `candle-core/src/pickle.rs`
- `candle-core/tests/archive_tests.rs`
- `Cargo.lock`
- `docs/FORK_OVERLAYS.md`
- `summary_bank.json`
- `Cargo.toml`
- `candle-core/Cargo.toml`
- `candle-core/src/cuda_backend/device.rs`
- `candle-core/src/cuda_backend/mod.rs`
- `candle-core/src/custom_op.rs`
- `candle-core/src/error.rs`
- `candle-core/src/lib.rs`
- `candle-core/src/metal_backend/device.rs`
- `candle-core/tests/custom_op_tests.rs`
- `candle-examples/Cargo.toml`
- `candle-transformers/src/models/snac.rs`
- `candle-transformers/src/models/vit.rs`
- `candle-ug/Cargo.toml`
- `candle-ug/src/lib.rs`

Shared hunks: Cargo.toml retains ug registration; core custom-op tests retain
ug_op alongside GPT-OSS's I32 cast regression; examples retains onig alongside
the existing model examples. CUDA cast/kernel build additions retain their
existing feature-overlay owners. The CUDA backend uses div_ceil for the
upstream small-reduction launch count to pass the pinned strict Clippy gate
without overflow-prone addition. Other inherited upstream files are not owned here.

CPU-option hunks own scoped Auto/GenericTiled/GenericRowwise selection and
checked generic buffer/scratch boundaries. Quantized tests adapt upstream's
undersized-output panic to a controlled error and prove deterministic mode
parity. Qwen rounding and LFM2-VL native Q8/F32 hunks retain their owners.

---
AI-edited: 2026-11-03 | agent=Codex/root | task=upstream-sync | change=retain compatibility ownership on the updated live upstream base
