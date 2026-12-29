# Qwen Model Compatibility Overlay

This overlay owns Candle-side Qwen3.5-family GGUF text and the pinned
Qwen3.8 image path. The maintained Q8 product default and EdgeSymbio adoption
are tracked separately. It also owns the Qwen4 CPU and hybrid GGUF decoder, PLE and their
replay fixtures. See
[Qwen4 status](../qwen4/STATUS.md).

It owns the Bonsai 2/2.5 transform-aware CPU text path and the tied-head
PTQ1_0 CUDA text path. See [the Bonsai CPU contract](../fork-compat/BONSAI_CPU.md)
and [the CUDA status](STATUS.md#bonsai-2-2b-ptq1_0-cuda).

## Owned additions

- `docs/qwen35/MOD_MANIFEST.md`
- `docs/qwen35/DECISIONS.md`
- `docs/qwen35/SOURCES.md`
- `docs/qwen35/STATUS.md`
- `docs/qwen35/VISION.md`
- `docs/qwen35/PERFORMANCE.md`
- `docs/qwen35/INTEGRATION.md`
- `docs/qwen35/HISTORY.md`
- `candle-examples/examples/qwen38/README.md`
- `candle-examples/examples/qwen38/main.rs`
- `candle-examples/examples/qwen38/capacity.rs`
- `candle-examples/examples/qwen38/picture.rs`
- `candle-examples/examples/qwen38/prompt.rs`
- `candle-transformers/src/models/qwen35/mod.rs`
- `candle-transformers/src/models/qwen35/admission.rs`
- `candle-transformers/src/models/qwen35/hadamard.rs`
- `candle-transformers/src/models/qwen35/hadamard_directory_tests.rs`
- `candle-transformers/src/models/qwen35/cpu.rs`
- `candle-transformers/src/models/qwen35/cpu/hadamard_tests.rs`
- `candle-transformers/src/models/qwen35/cpu/recovery_tests.rs`
- `candle-transformers/src/models/qwen35/cpu/projection_tests.rs`
- `candle-transformers/src/models/qwen35/cpu/ptq1_cuda_tests.rs`
- `candle-transformers/src/models/qwen35/qwen38_parity.rs`
- `candle-transformers/src/models/qwen35/qwen38_vision_parity.rs`
- `candle-transformers/src/models/qwen35/vision.rs`
- `candle-transformers/src/models/qwen35/vision_math.rs`
- `candle-transformers/src/models/qwen3_vl/mod.rs`
- `candle-transformers/src/models/qwen3_vl/vision.rs`
- `candle-transformers/src/models/qwen3_vl/conv3d_temporal_2.rs`
- `candle-core/src/quantized/avx.rs`
- `candle-core/src/quantized/k_quants.rs`
- `candle-core/src/quantized/cuda.rs`
- `candle-core/src/quantized/metal/moe.rs`
- `candle-core/src/quantized/fast_mmvq.rs`
- `candle-core/src/quantized/mod.rs`
- `candle-core/src/quantized/iq1_m.rs`
- `candle-core/src/quantized/iq2.rs`
- `candle-core/src/quantized/iq3_s.rs`
- `candle-core/src/quantized/iq3_xxs.rs`
- `candle-core/src/quantized/iq3_xxs_tests.rs`
- `candle-core/src/quantized/iq4_xs.rs`
- `candle-core/src/quantized/iq_codebooks/LICENSE`
- `candle-core/src/quantized/iq_codebooks/iq1_m.bin`
- `candle-core/src/quantized/iq_codebooks/iq2_s.bin`
- `candle-core/src/quantized/iq_codebooks/iq2_xs.bin`
- `candle-core/src/quantized/iq_codebooks/iq2_xxs.bin`
- `candle-core/src/quantized/iq_codebooks/iq3_s.bin`
- `candle-core/src/quantized/iq_cpu.rs`
- `candle-core/src/quantized/repack_x86.rs`
- `candle-kernels/src/mmvq_gguf.cu`
- `scripts/qwen35/run-bounded-parity.ps1`
- `scripts/qwen35/run-bounded-performance.ps1`
- `scripts/qwen35/run-bounded-cuda.ps1`
- `scripts/qwen35/probe-llama-batch.ps1`
- `scripts/qwen35/llama-layer-probe.cpp`
- `scripts/qwen35/run-bounded-layer-probe.ps1`
- `tests/fixtures/qwen35_codename_b/README.md`
- `tests/fixtures/qwen35_codename_b/inspection.json`
- `tests/fixtures/qwen35_codename_b/reference.json`

## Qwen4 additions

- `candle-examples/examples/qwen4/document.rs`
- `candle-examples/examples/qwen4/document_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_kv.rs`
- `docs/qwen4/LONG_CONTEXT.md`

- `candle-kernels/src/qwen4.cu`
- `candle-examples/examples/qwen4/requests.rs`
- `candle-kernels/src/qwen4_attention.cuh`
- `candle-kernels/src/qwen4_dense.cuh`
- `candle-kernels/src/qwen4_scan.cuh`
- `candle-transformers/src/models/qwen4/gguf_attention_cuda.rs`
- `candle-transformers/src/models/qwen4/gguf_dense_cuda.rs`
- `candle-transformers/src/models/qwen4/gguf_placement.rs`
- `candle-transformers/src/models/qwen4/gguf_q8_cuda.rs`
- `candle-transformers/src/models/qwen4/gguf_residual_cuda.rs`
- `candle-transformers/src/models/qwen4/gguf_routed_cuda.rs`
- `candle-transformers/src/models/qwen4/gguf_expert_graph.rs`
- `candle-transformers/src/models/qwen4/gguf_routed_cuda_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_scan_cuda.rs`
- `docs/qwen4/RESIDENT_CUDA.md`
- `tools/qwen4/resident_experts.py`
- `tools/qwen4/build_dma_observer.py`
- `tools/qwen4/cuda_copy.py`
- `tools/qwen4/cuda_copy_probe.cpp`
- `tools/qwen4/cupti_control.cpp`
- `tools/qwen4/cupti_control.py`
- `tools/qwen4/cupti_worker.cpp`
- `tools/qwen4/cupti_worker.py`
- `tools/qwen4/dma_copy.py`
- `tools/qwen4/dma_observer.h`
- `tools/qwen4/dma_packet.h`
- `tools/qwen4/hags_compare.py`
- `tools/qwen4/hags_controller.py`
- `tools/qwen4/hags_plan.py`
- `tools/qwen4/hags_supervisor.py`
- `tools/qwen4/hags_windows.py`
- `tools/qwen4/lts_failure.py`
- `tools/qwen4/lts_worker.py`
- `tools/qwen4/paired_copy.py`
- `tools/qwen4/qualify_lts.py`
- `tools/qwen4/single_worker.py`
- `tools/qwen4/test_cuda_copy.py`
- `tools/qwen4/test_cupti_worker.py`
- `tools/qwen4/test_dma_copy.py`
- `tools/qwen4/test_dma_observer.cpp`
- `tools/qwen4/test_dma_observer.py`
- `tools/qwen4/test_dma_packet.cpp`
- `tools/qwen4/test_hags_compare.py`
- `tools/qwen4/test_hags_controller.py`
- `tools/qwen4/test_hags_supervisor.py`
- `tools/qwen4/test_lts_failure.py`
- `tools/qwen4/test_lts_worker.py`
- `tools/qwen4/test_paired_copy.py`
- `tools/qwen4/test_single_worker.py`
- `tools/qwen4/test_wddm_clock.py`
- `tools/qwen4/test_wddm_timing.py`
- `tools/qwen4/wddm_clock.py`
- `tools/qwen4/wddm_sensor.py`
- `tools/qwen4/wddm_timing.py`
- `tools/qwen4/wddm_trace.cpp`
- `tools/qwen4/test_resident_experts.py`
- `candle-transformers/src/models/qwen4/gguf_expert_cache.rs`
- `candle-transformers/src/models/qwen4/gguf_generation.rs`
- `candle-transformers/src/models/qwen4/json_object.rs`
- `candle-transformers/src/models/qwen4/gguf_hybrid.rs`
- `candle-transformers/src/models/qwen4/gguf_hybrid_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_profile_tests.rs`
- `docs/qwen4/HYBRID.md`
- `tools/qwen4/expert_reuse.py`
- `tools/qwen4/test_expert_reuse.py`
- `tools/qwen4/verify_hybrid.py`
- `tools/qwen4/test_verify_hybrid.py`

- `candle-transformers/src/models/qwen4/gguf_decode_route_probe.rs`
- `candle-transformers/src/models/qwen4/gguf_ternary.rs`
- `candle-transformers/src/models/qwen4/gguf_ternary_row_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_gsq_rco.rs`
- `candle-transformers/src/models/qwen4/gguf_gsq_rco_parity.rs`
- `candle-transformers/src/models/qwen4/gguf_gsq_rco_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_mixed.rs`
- `candle-transformers/src/models/qwen4/gsq_rco_slots.tsv`
- `candle-transformers/tests/qwen4_mixed_split.rs`
- `candle-transformers/src/models/qwen4/mod.rs`
- `candle-transformers/src/models/qwen4/ngram.rs`
- `candle-transformers/src/models/qwen4/ngram_tests.rs`
- `candle-transformers/src/models/qwen4/ple_rows.rs`
- `candle-transformers/src/models/qwen4/ple_rows_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_ple_rows.rs`
- `candle-transformers/src/models/qwen4/gguf_ple_rows_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_gdn.rs`
- `candle-transformers/src/models/qwen4/gguf_gdn_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_moe.rs`
- `candle-transformers/src/models/qwen4/gguf_ple_weights.rs`
- `candle-transformers/src/models/qwen4/gguf_ple_weights_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_prefix.rs`
- `candle-transformers/src/models/qwen4/gguf_prefix_memory.rs`
- `candle-transformers/src/models/qwen4/gguf_prefix_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_qsa.rs`
- `candle-transformers/src/models/qwen4/gguf_qsa_tests.rs`
- `candle-transformers/src/models/qwen4/gguf_router.rs`
- `candle-transformers/src/models/qwen4/gguf_split.rs`
- `candle-transformers/src/models/qwen4/gguf_text.rs`
- `candle-transformers/src/models/qwen4/gguf_weight.rs`
- `candle-transformers/src/models/qwen4/layer_math.rs`
- `candle-transformers/src/models/qwen4/ple.rs`
- `candle-transformers/src/models/qwen4/ple_tests.rs`
- `candle-transformers/src/models/qwen4/moe.rs`
- `candle-transformers/src/models/qwen4/moe_tests.rs`
- `candle-transformers/src/models/qwen4/moe_probe_tests.rs`
- `candle-transformers/src/models/qwen4/bf16_projection.rs`
- `candle-transformers/src/models/qwen4/gdn.rs`
- `candle-transformers/src/models/qwen4/gdn_prefill.rs`
- `candle-transformers/src/models/qwen4/gdn_gguf.rs`
- `candle-transformers/src/models/qwen4/gdn_qkv.rs`
- `candle-transformers/src/models/qwen4/gdn_tests.rs`
- `candle-transformers/src/models/qwen4/gdn_probe_tests.rs`
- `candle-transformers/src/models/qwen4/qsa.rs`
- `candle-transformers/src/models/qwen4/qsa_tests.rs`
- `docs/qwen4/DISCOVERIES.md`
- `docs/qwen4/CPU_ADMISSION.md`
- `docs/qwen4/SOURCES.md`
- `docs/qwen4/GGUF_CPU_REPLAY.md`
- `docs/qwen4/STATUS.md`
- `docs/qwen4/TODO.md`
- `docs/qwen4/sources.lock.json`
- `docs/qwen4/upstream-reuse.json`
- `tests/fixtures/qwen4/README.md`
- `tests/fixtures/qwen4/iq3_xxs_core.bin`
- `tests/fixtures/qwen4/iq4_xs_core.bin`
- `tests/fixtures/qwen4/iq_routed_core.bin`
- `tests/fixtures/qwen4/checkpoint-config.json`
- `tests/fixtures/qwen4/checkpoint-ple-constants.json`
- `tests/fixtures/qwen4/ngram-golden.json`
- `tools/qwen4/intake.py`
- `tools/qwen4/inventory.py`
- `tools/qwen4/cpu_admission.py`
- `tools/qwen4/test_cpu_admission.py`
- `tools/qwen4/test_inventory.py`
- `tools/qwen4/ngram_oracle.py`
- `tools/qwen4/ple_oracle.py`
- `tests/fixtures/qwen4/ple-layer-golden.json`
- `tests/fixtures/qwen4/moe-golden.json`
- `tools/qwen4/moe_oracle.py`
- `tools/qwen4/moe_probe.py`
- `tools/qwen4/test_moe_probe.py`
- `tests/fixtures/qwen4/gdn-golden.json`
- `tools/qwen4/gdn_oracle.py`
- `tools/qwen4/gdn_probe.py`
- `tools/qwen4/test_gdn_probe.py`
- `tests/fixtures/qwen4/qsa-golden.json`
- `tools/qwen4/qsa_oracle.py`
- `tools/qwen4/test_intake.py`
- `docs/qwen4/tokenizer.lock.json`
- `tools/qwen4/tokenizer_oracle.py`
- `tools/qwen4/test_tokenizer_oracle.py`
- `tests/fixtures/qwen4/tokenizer-golden.json`
- `candle-transformers/src/models/qwen4/attention.rs`
- `candle-transformers/src/models/qwen4/attention_tests.rs`
- `candle-transformers/src/models/qwen4/attention_probe_tests.rs`
- `candle-transformers/src/models/qwen4/config.rs`
- `candle-transformers/src/models/qwen4/model.rs`
- `candle-transformers/src/models/qwen4/model_tests.rs`
- `candle-examples/examples/qwen4/main.rs`
- `candle-transformers/src/models/qwen4/serial.rs`
- `candle-transformers/src/models/qwen4/serial_files.rs`
- `candle-transformers/src/models/qwen4/serial_tests.rs`
- `candle-transformers/src/models/qwen4/q8.rs`
- `candle-transformers/src/models/qwen4/q8_tests.rs`
- `candle-transformers/src/models/qwen4/q8_probe_tests.rs`
- `candle-transformers/src/models/qwen4/q8_routed_probe_tests.rs`
- `candle-transformers/src/models/qwen4/tokenizer.rs`
- `candle-transformers/src/models/qwen4/tokenizer_chat.rs`
- `candle-transformers/src/models/qwen4/tokenizer_tests.rs`
- `tools/qwen4/attention_oracle.py`
- `tools/qwen4/attention_probe.py`
- `tools/qwen4/model_oracle.py`
- `tools/qwen4/eval_packet.py`
- `tools/qwen4/test_eval_packet.py`
- `tools/qwen4/route_census.py`
- `tools/qwen4/test_route_census.py`
- `tools/qwen4/ternary_expert_export.py`
- `tools/qwen4/test_ternary_expert_export.py`
- `docs/qwen4/ptq1-expert-103.lock.json`
- `tools/qwen4/ternary_row_oracle.py`
- `tools/qwen4/test_ternary_row_oracle.py`
- `tools/qwen4/gguf_inventory.py`
- `tools/qwen4/iq1_m_fixture.rs`
- `tools/qwen4/iq2_s_fixture.rs`
- `tools/qwen4/iq2_xs_fixture.rs`
- `tools/qwen4/iq2_xxs_fixture.rs`
- `tools/qwen4/iq3_s_fixture.rs`
- `tools/qwen4/iq3_xxs_fixture.py`
- `tools/qwen4/iq3_xxs_fixture.rs`
- `tools/qwen4/iq3_xxs_row_fixture.py`
- `tools/qwen4/iq4_xs_fixture.rs`
- `tools/qwen4/iq_fixture_dot.rs`
- `tools/qwen4/iq_fixture_float.rs`
- `tools/qwen4/iq_fixture_q8.rs`
- `tools/qwen4/test_gguf_inventory.py`
- `tests/fixtures/qwen4/attention-golden.json`
- `tests/fixtures/qwen4/model-golden.json`

## Shared paths

- `.gitattributes`
- `candle-kernels/src/ffi.rs`
- `candle-kernels/src/lib.rs`
- `candle-kernels/src/quantized.cu`
- `candle-transformers/src/models/mod.rs`
- `docs/FORK_OVERLAYS.md`
- `docs/lfm2-vl/STATUS.md`
- `docs/lfm2-vl/TODO.md`
- `scripts/verify-fork-overlays.sh`
- `summary_bank.json`

All shared paths are listed in the root registry. The LFM2-VL and GPT-OSS
overlays retain independent implementation and proof ownership.
The Qwen example uses the Pillow RGB resizer from `candle-vlm::image`.

---
AI-edited: 2026-12-05T22:50:20-05:00 | agent=Codex/root | task=docs | change=bind the exact GGUF CPU session proof and replay
AI-edited: 2026-12-07 | agent=Codex/root | task=closeout | change=register the Qwen4 IQ storage and GSQ-RCO CPU session
AI-edited: 2026-12-10 | agent=Codex/root | task=closeout | change=register the pinned Qwen4 PTQ1 CPU and grading sources
AI-edited: 2026-12-11 | agent=Codex/root | task=qwen4-hybrid | change=register the Qwen4 hybrid path and shared CUDA module registry
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=register the Qwen4 CPU expert reuse analysis and tests
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=register the session-local Q4_K_M CPU expert cache
AI-edited: 2026-12-11 | agent=Codex/root | task=work | change=register the Qwen4 GGUF CPU generation path
AI-edited: 2026-12-13 | agent=Codex/root | task=work | change=register the long-context CPU sources and replay guide
AI-edited: 2026-12-26T23:41:26-05:00 | agent=Codex/root | task=docs | change=register the model-free CUPTI retirement control

---
AI-edited: 2026-12-27T10:20:41-05:00 | agent=Codex/root | task=docs | change=register the optional one-row CUDA expert graph
