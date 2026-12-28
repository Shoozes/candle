# LFM2-VL Mod File Manifest

This manifest separates the LFM2-VL mod overlay from the integrated Candle fork. It is the publication allowlist authority; files not represented here must not be staged merely because they exist in the worktree.

## Classification Rule

- Model and compatibility baseline: Candle 0.11.0 at `31f35b147389700ed2a178ee66a91c3cc25cc80d`.
- Live overlay baseline: Hugging Face `9c1fcffaf956fcfd629fdddc9fc25adefb95c052` after the November 29 upstream sync. Frozen release expectations retain `c68b2499`. Historical unshipped August candidate inputs used `6f74e7c390c717f8fd34f23ce02aceb058173370`.
- Historical mod checkpoint: `c9b60f0b906fa8fe70423295e2e1164648a8fa53` on `feat/lfm2-vl-mmproj`; that branch is retained as evidence, not used as a second publication line.
- Current local LFM2-VL overlay: 232 paths, exactly 20 fork-origin modifications and 212 mod-owned additions. The repository-wide overlay registry owns union completeness; this manifest remains specific to LFM2-VL. Historical receipts retain their original inventory; the current five-overlay release contract supersedes the unshipped August candidate.
- A **fork-origin modification** is a path that exists in the current publication baseline and is intentionally changed by this mod.
- A **mod-owned addition** is a path absent from the current publication baseline and created for this project.
- “Mod-owned” describes repository provenance, not third-party authorship. External source and license provenance remains authoritative in `SOURCES.md` and `LICENSE_NOTES.md`.
- Every other tracked path is inherited unchanged from the Candle fork.

## Fork-Origin Files Intentionally Modified

Exactly these twenty baseline files contain LFM2-VL or combined-release changes:

| Path | LFM2-VL reason |
| --- | --- |
| `.github/workflows/ci_cuda.yaml` | Limit the inherited private AWS CUDA runner job to the upstream repository so fork pull requests skip instead of failing before checkout. |
| `.github/workflows/rust-ci.yml` | Pin the release compiler and action revisions and require the tracked lock for the portability matrix. |
| `.gitignore` | Track the release lock while excluding local reference environments, caches, downloads, production models, and generated artifacts. |
| `CHANGELOG.md` | Record the reusable public LFM2-VL hybrid loader; this shared path is registered in `docs/FORK_OVERLAYS.md`. |
| `README.md` | Add the discoverable LFM2.5-VL example and support-boundary entry for this fork. |
| `Cargo.toml` | Register the new `candle-vlm` workspace crate and its shared dependencies. |
| `candle-core/src/quantized/gguf_file.rs` | Add bounded GGUF directory parsing and validation used by direct MMProj loading. |
| `candle-examples/Cargo.toml` | Wire the new LFM2-VL example to its runtime and fixture dependencies. |
| `candle-examples/examples/lfm2/main.rs` | Preserve and prove current LFM2.5 text configuration compatibility. |
| `candle-examples/examples/quantized-lfm2/main.rs` | Demonstrate scoped CPU quantized scheduling with pre-load device validation. |
| `candle-core/tests/custom_op_tests.rs` | Prove the CUDA I32-to-F32 cast used by packed vision masks. |
| `candle-kernels/build.rs` | Pass MSVC's conforming-preprocessor switch through nvcc for CUDA 13.3/CCCL builds. |
| `candle-kernels/src/cast.cu` | Add the CUDA I32-to-F32 cast required by packed vision mask validation. |
| `candle-transformers/Cargo.toml` | Add dependencies required by LFM2-VL loading and verification. |
| `candle-transformers/src/models/lfm2.rs` | Normalize LFM2.5 configuration and add dense embedding-driven forwarding/cache support. |
| `candle-transformers/src/models/mod.rs` | Register the new SigLIP2 and LFM2-VL model modules. |
| `candle-transformers/src/models/quantized_lfm2.rs` | Add validated GGUF metadata, tied-output handling, optional retained Q8 token rows, embedding-driven forwarding, cache support, and hash-bound text adapter switching for hybrid execution. |
| `candle-core/src/quantized/mod.rs` | Add call-scoped strict native Q8 admission and CPU dispatch counting without changing ordinary callers. |
| `candle-core/src/quantized/cuda.rs` | Reject forced dense d1 CUDA execution, select bounded four-row Q8/F32 reuse and report actual dispatch; Qwen owns its separate activation scope. |
| `candle-kernels/src/lib.rs` | Register the opt-in Q8 weight/F32 activation kernel while preserving existing module IDs. |

No other file from the integrated Candle publication baseline is part of the mod delta.

## Mod-Owned Runtime and Example Additions

### LFM2 text preservation example

- `candle-examples/examples/lfm2-preservation.rs`
- `candle-examples/examples/lfm2-w3-probe.rs`

### LFM2-VL example

- `candle-examples/examples/lfm2-vl/README.md`
- `candle-examples/examples/lfm2-vl/args.rs`
- `candle-examples/examples/lfm2-vl/loading.rs`
- `candle-examples/examples/lfm2-vl/main.rs`
- `candle-examples/examples/lfm2-vl/native_checkpoint.rs`
- `candle-examples/examples/lfm2-vl/native_loading.rs`
- `candle-examples/examples/lfm2-vl/native_loading/types.rs`
- `candle-examples/examples/lfm2-vl/native_loading/load.rs`
- `candle-examples/examples/lfm2-vl/native_loading/inventory.rs`
- `candle-examples/examples/lfm2-vl/runner.rs`
- `candle-examples/examples/lfm2-vl/runner/types.rs`
- `candle-examples/examples/lfm2-vl/runner/runtime.rs`
- `candle-examples/examples/lfm2-vl/runner/run.rs`
- `candle-examples/examples/lfm2-vl/runner/generation.rs`
- `candle-examples/examples/lfm2-vl/runner/benchmark.rs`
- `candle-examples/examples/lfm2-vl/runner/evidence.rs`
- `candle-examples/examples/lfm2-vl/trace.rs`

### Transformer models and loaders

- `candle-transformers/src/models/quantized_lfm2/lora.rs`
- `candle-transformers/src/models/quantized_lfm2/shortconv.rs`
- `candle-transformers/src/models/quantized_lfm2/embedding.rs`
- `candle-transformers/src/models/quantized_lfm2/embedding/tests.rs`
- `candle-transformers/src/models/lfm2/config.rs`
- `candle-transformers/src/models/lfm2/cache.rs`
- `candle-transformers/src/models/lfm2/layers.rs`
- `candle-transformers/src/models/lfm2/model.rs`
- `candle-transformers/src/models/siglip2.rs`
- `candle-transformers/src/models/siglip2/config.rs`
- `candle-transformers/src/models/siglip2/embeddings.rs`
- `candle-transformers/src/models/siglip2/encoder.rs`
- `candle-transformers/src/models/siglip2/model.rs`
- `candle-transformers/src/models/siglip2/interpolation.rs`
- `candle-transformers/src/models/lfm2_vl/config.rs`
- `candle-transformers/src/models/lfm2_vl/gguf.rs`
- `candle-transformers/src/models/lfm2_vl/gguf/types.rs`
- `candle-transformers/src/models/lfm2_vl/gguf/loading.rs`
- `candle-transformers/src/models/lfm2_vl/gguf/metadata.rs`
- `candle-transformers/src/models/lfm2_vl/gguf/inventory.rs`
- `candle-transformers/src/models/lfm2_vl/gguf/metadata_values.rs`
- `candle-transformers/src/models/lfm2_vl/linear.rs`
- `candle-transformers/src/models/lfm2_vl/mod.rs`
- `candle-transformers/src/models/lfm2_vl/model.rs`
- `candle-transformers/src/models/lfm2_vl/model/types.rs`
- `candle-transformers/src/models/lfm2_vl/model/runtime.rs`
- `candle-transformers/src/models/lfm2_vl/model/encoding.rs`
- `candle-transformers/src/models/lfm2_vl/model/merge.rs`
- `candle-transformers/src/models/lfm2_vl/model/config_ext.rs`
- `candle-transformers/src/models/lfm2_vl/projector.rs`
- `candle-transformers/src/models/lfm2_vl/weights.rs`
- `candle-transformers/src/models/lfm2_vl/weights/manifest.rs`
- `candle-transformers/src/models/lfm2_vl/weights/runtime.rs`
- `candle-transformers/src/models/lfm2_vl/weights/safetensors.rs`

### Rust-native vision-language processing crate

- `candle-vlm/Cargo.toml`
- `candle-vlm/README.md`
- `candle-vlm/src/lib.rs`
- `candle-vlm/src/image.rs`
- `candle-vlm/src/lfm2_vl/config.rs`
- `candle-vlm/src/lfm2_vl/loading.rs`
- `candle-vlm/src/lfm2_vl/mod.rs`
- `candle-vlm/src/lfm2_vl/processor.rs`
- `candle-vlm/src/lfm2_vl/processor/types.rs`
- `candle-vlm/src/lfm2_vl/processor/entry.rs`
- `candle-vlm/src/lfm2_vl/processor/budget.rs`
- `candle-vlm/src/lfm2_vl/processor/crops.rs`
- `candle-vlm/src/lfm2_vl/processor/helpers.rs`
- `candle-vlm/src/lfm2_vl/prompt.rs`
- `candle-vlm/src/lfm2_vl/prompt/types.rs`
- `candle-vlm/src/lfm2_vl/prompt/tokens.rs`
- `candle-vlm/src/lfm2_vl/prompt/expand.rs`
- `candle-vlm/src/lfm2_vl/prompt/validation.rs`
- `candle-vlm/src/lfm2_vl/prompt/image_block.rs`
- `candle-vlm/src/lfm2_vl/prompt/helpers.rs`
- `candle-vlm/src/lfm2_vl/types.rs`

## Mod-Owned Project Control and Evidence

### Repository control and design documents
- `.gitattributes`
- `AGENTS.md`
- `docs/lfm2-vl/DECISIONS.md`
- `docs/lfm2-vl/FAILURE_LOG.md`
- `docs/lfm2-vl/HISTORY.md`
- `docs/lfm2-vl/LFM2_230M.md`
- `docs/lfm2-vl/LICENSE_NOTES.md`
- `docs/lfm2-vl/MOD_MANIFEST.md`
- `docs/lfm2-vl/MODULE_LAYOUT.md`
- `docs/lfm2-vl/PARITY.md`
- `docs/lfm2-vl/SOURCES.md`
- `docs/lfm2-vl/SPEC.md`
- `docs/lfm2-vl/START_HERE.md`
- `docs/lfm2-vl/STATUS.md`
- `docs/lfm2-vl/TENSOR_MAP.md`
- `docs/lfm2-vl/TODO.md`
- `docs/lfm2-vl/UPSTREAM_SYNC.md`
- `docs/lfm2-vl/history/BOOTSTRAP_AND_PHASE_GUIDE.md`
- `summary_bank.json`

### Local verification scripts

- `.tools/git-askpass.cmd`
- `.tools/git-askpass.ps1`
- `.tools/gitpush.ps1`
- `.tools/verify-before-push.ps1`
- `scripts/tests/test-gitpush.ps1`
- `scripts/lfm2-vl/env-report.sh`
- `scripts/lfm2-vl/preflight.ps1`
- `scripts/lfm2-vl/q2-cuda-job.ps1`
- `scripts/lfm2-vl/q2_cuda_sequence.py`
- `scripts/lfm2-vl/q2_cuda_windows.py`
- `scripts/lfm2-vl/replay-context-delivery.py`
- `scripts/lfm2-vl/run-bounded-oracle.ps1`
- `scripts/lfm2-vl/test-bounded-oracle.ps1`
- `scripts/lfm2-vl/test-preflight.ps1`
- `scripts/lfm2-vl/test-q2-cuda-sequence.py`
- `scripts/lfm2-vl/test-summary-bank.ps1`
- `scripts/lfm2-vl/verify-baseline.sh`
- `scripts/lfm2-vl/verify-mod-manifest.sh`
- `scripts/lfm2-vl/verify-module-layout.py`
- `scripts/lfm2-vl/verify-summary-bank.ps1`

### Combined-release reproducibility

- `Cargo.lock`
- `rust-toolchain.toml`
- `docs/releases/CANDLE_OVERLAYS_MVP_0.2.0.md`
- `scripts/release/candle-overlays-mvp-0.2.0.expectations.json`
- `scripts/release/test-write-candle-overlays-receipt.ps1`
- `scripts/release/write-candle-overlays-receipt.ps1`

### Committed deterministic fixtures

- `tests/fixtures/lfm2_vl_tiny/README.md`
- `tests/fixtures/lfm2_vl_tiny/manifest.json`
- `tests/fixtures/lfm2_vl_tiny/metadata.json`
- `tests/fixtures/lfm2_vl_tiny/tensors.safetensors`
- `tests/fixtures/lfm2_vl_processor_tiny/README.md`
- `tests/fixtures/lfm2_vl_processor_tiny/manifest.json`
- `tests/fixtures/lfm2_vl_processor_tiny/metadata.json`
- `tests/fixtures/lfm2_vl_processor_tiny/tensors.safetensors`
- `tests/fixtures/lfm2_vl_mmproj_tiny/README.md`
- `tests/fixtures/lfm2_vl_mmproj_tiny/mmproj.json`
- `tests/fixtures/lfm2_vl_mmproj_tiny/mmproj.safetensors`
- `tests/fixtures/lfm2_vl_mmproj_tiny/processor_config.json`
- `tests/fixtures/lfm2_vl_mmproj_tiny/source_model_config.json`
- `tests/fixtures/lfm2_vl_loader_tiny/README.md`
- `tests/fixtures/lfm2_vl_loader_tiny/manifest.json`
- `tests/fixtures/lfm2_vl_loader_tiny/mmproj-dense.gguf`
- `tests/fixtures/lfm2_vl_loader_tiny/mmproj-q8.gguf`
- `tests/fixtures/lfm2_vl_loader_tiny/text.gguf`
- `tests/fixtures/lfm2_vl_loader_tiny/tokenizer.json`

### Export, inspection, and reference tools

- `tools/export_lfm2_vl_mmproj.py`
- `tools/lfm2/compression.py`
- `tools/lfm2/output_contract.py`
- `tools/lfm2/preservation.py`
- `tools/lfm2/qad350.py`
- `tools/lfm2/test_compression.py`
- `tools/lfm2/w3.py`
- `tools/lfm2/w3_study.py`
- `tools/lfm2_vl/README.md`
- `tools/lfm2_vl/reference-lock.json`
- `tools/lfm2_vl/reference/README.md`
- `tools/lfm2_vl/reference/acquire_snapshot.py`
- `tools/lfm2_vl/reference/export_fixtures.py`
- `tools/lfm2_vl/reference/export_processor_fixture.py`
- `tools/lfm2_vl/reference/production_trace.py`
- `tools/lfm2_vl/reference/compare_traces.py`
- `tools/lfm2_vl/reference/inspect_artifact.py`
- `tools/lfm2_vl/reference/inspect_config.py`
- `tools/lfm2_vl/reference/inspect_gguf_header.py`
- `tools/lfm2_vl/reference/manifest.py`
- `tools/lfm2_vl/reference/requirements-reference.in`
- `tools/lfm2_vl/reference/requirements-reference.txt`
- `tools/lfm2_vl/reference/requirements-reference-windows.txt`
- `tools/lfm2_vl/reference/tensor_dump.py`
- `tools/lfm2_vl/reference/verify_environment.py`
- `tools/lfm2_vl/reference/test_acquire_snapshot.py`
- `tools/lfm2_vl/reference/test_gguf_header.py`
- `tools/lfm2_vl/reference/test_mmproj_exporter.py`
- `tools/lfm2_vl/reference/test_reference_tools.py`

### Reusable d1 decisions

The standalone example owns exclusive streamed tensor publication and final
artifact recheck before report completion. Its five output controls are executed
by `.tools/verify-before-push.ps1`; model/kernel receipt identities are unchanged.

- `candle-core/src/quantized/native_q8.rs`
- `candle-core/src/quantized/native_q8_cpu.rs`
- `candle-core/src/quantized/native_q8_cpu/tests.rs`
- `candle-kernels/src/native_q8_f32.cu`
- `candle-vlm/src/image/bicubic.rs`
- `candle-vlm/src/image/pillow.rs`
- `candle-transformers/src/models/lfm2_d1.rs`
- `docs/lfm2-vl/D1.md`
- `docs/lfm2-vl/D1_LOADING.md`
- `docs/lfm2-vl/licenses/PILLOW_LICENSE.txt`
- `candle-vlm/src/lfm2_d1/image_cap.rs`
- `candle-vlm/src/lfm2_d1/backend.rs`
- `candle-vlm/src/lfm2_d1/loading.rs`
- `candle-vlm/src/lfm2_d1/mod.rs`
- `candle-vlm/src/lfm2_d1/prompt.rs`
- `candle-vlm/src/lfm2_d1/profiling.rs`
- `candle-vlm/src/lfm2_d1/render_state.rs`
- `candle-vlm/src/lfm2_d1/session.rs`
- `candle-vlm/src/lfm2_d1/tests.rs`
- `candle-vlm/src/lfm2_d1/tests/embedding.rs`
- `candle-vlm/src/lfm2_d1/tests/text_only.rs`
- `candle-vlm/src/lfm2_d1/types.rs`
- `candle-examples/examples/lfm2-d1/files.rs`
- `candle-examples/examples/lfm2-d1/main.rs`
- `candle-examples/examples/lfm2-d1/README.md`
- `tools/lfm2_vl/d1/export_policy_goldens.py`
- `tools/lfm2_vl/d1/prepare_study.py`
- `tools/lfm2_vl/d1/reference-lock.json`
- `tools/lfm2_vl/d1/verify_run.py`
- `tools/lfm2_vl/d1/test_verify_run.py`
- `tools/lfm2_vl/d1/cpu_oracle.py`
- `tools/lfm2_vl/d1/oracle_weights.py`
- `tools/lfm2_vl/d1/test_oracle_weights.py`
- `tools/lfm2_vl/d1/export_resize_goldens.py`
- `tools/lfm2_vl/d1/compare_runs.py`
- `docs/lfm2-vl/MAINTAINED_MODELS.md`
- `tools/lfm2_vl/d1/compare_text_loading.py`
- `tools/lfm2_vl/d1/test_compare_text_loading.py`
- `docs/lfm2-vl/licenses/TORCH_LICENSE.txt`
- `tests/fixtures/lfm2_d1_tiny/torchvision-bicubic.json`
- `tests/fixtures/lfm2_d1_tiny/bicubic.json`
- `tests/fixtures/lfm2_d1_tiny/manifest.json`
- `tests/fixtures/lfm2_d1_tiny/policy.json`
- `tests/fixtures/lfm2_d1_tiny/README.md`
- `tests/fixtures/lfm2_d1_tiny/tokenizer.json`

## Never Publish From the Local Worktree

- `.tools/.secrets/`, local test-mode markers/verifiers, and any unregistered
  `.tools/` descendant. The four registered publication scripts above are
  reviewed source; their runtime credentials are not.
- `.venv/`, `artifacts/`, `downloads/`, `models/`, Hugging Face caches, or generated reference outputs.
- Production model weights, authentication material, or ad hoc local logs.

Publication must use the union of registered overlay manifests, followed by
`bash scripts/verify-fork-overlays.sh`, `git diff --cached --name-status`,
`git diff --cached --check`, and a staged secret/name audit. Broad staging
commands are prohibited. The LFM2-VL verifier remains independently runnable
and does not absorb unfinished diffusion paths.

---
AI-edited: 2026-11-03 | agent=Codex/root | task=upstream-sync | change=advance the live provenance base while retaining frozen release inventories
AI-edited: 2026-12-01 | agent=Codex/root | task=context-delivery-replay | change=register the replay verifier in its owning overlay
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-cuda-work | change=record bounded qualification progress
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-successor-cuda-owner | change=close clean CPU parity and bind the CUDA admission path
