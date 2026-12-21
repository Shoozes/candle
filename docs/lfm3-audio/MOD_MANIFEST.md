# LFM3-Audio overlay

This independent overlay owns reusable native LFM3-Audio operations and their
finite example. D1, diffusion, GPT, Qwen and fork compatibility retain their
source-bound behavior and acceptance. Current work does not alter released
MVP inventories or consumer pins.

## Owned additions

- `docs/lfm3-audio/MOD_MANIFEST.md`
- `docs/lfm3-audio/STATUS.md`
- `docs/lfm3-audio/TODO.md`
- `docs/lfm3-audio/SOURCES.md`
- `docs/lfm3-audio/HISTORY.md`
- `docs/lfm3-audio/TERNARY.md`
- `docs/lfm3-audio/D1_2B.md`
- `candle-transformers/src/models/lfm3/mod.rs`
- `candle-transformers/src/models/lfm3/decision.rs`
- `candle-transformers/src/models/lfm3/config.rs`
- `candle-transformers/src/models/lfm3/layers.rs`
- `candle-transformers/src/models/lfm3/tests.rs`
- `candle-transformers/src/models/lfm3/packed.rs`
- `candle-transformers/src/models/lfm3/real.rs`
- `candle-transformers/src/models/lfm3/real/gguf.rs`
- `candle-transformers/src/models/lfm3/real/gguf/scale_derivative.rs`
- `candle-transformers/src/models/lfm3_audio/mod.rs`
- `candle-transformers/src/models/lfm3_audio/encoder.rs`
- `candle-transformers/src/models/lfm3_audio/features.rs`
- `candle-transformers/src/models/liquid_codec/mod.rs`
- `candle-transformers/src/models/liquid_codec/signal.rs`
- `candle-transformers/src/models/liquid_codec/stream.rs`
- `candle-examples/examples/lfm3-audio/main.rs`
- `candle-examples/examples/lfm3-text.rs`
- `candle-examples/examples/d1-2b.rs`
- `tools/lfm3/d1_2b_reference.py`
- `tools/lfm3/d1_2b_genace.py`
- `tools/lfm3/d1_2b_dataset.py`
- `tools/lfm3/d1_2b_grounded.py`
- `tools/lfm3/test_d1_2b_genace.py`
- `tools/lfm3/test_d1_2b_verified.py`
- `tools/lfm3/d1_2b_genuni.py`
- `tools/lfm3/d1_2b_genuni_fixtures.py`
- `tools/lfm3/test_d1_2b_genuni.py`
- `tools/lfm3/d1_2b_public_witness.py`
- `tools/lfm3/d1_2b_guarded.py`
- `tools/lfm3/test_d1_2b_guarded.py`
- `tools/lfm3/d1_2b_generalized_witness.py`
- `tools/lfm3/test_d1_2b_generalized.py`
- `tools/lfm3/compare_probes.py`
- `tools/lfm3/extract_bounded_report.py`
- `tools/lfm3/verify_cpu_handoff.py`
- `tools/lfm3/test_cpu_handoff.py`
- `tools/lfm3/verify_bundle_run.py`
- `tools/lfm3/test_bundle_run.py`
- `tools/lfm3/verify_device_run.py`
- `tools/lfm3/prepare_device_run.py`
- `tools/lfm3/test_device_run.py`
- `tools/lfm3/reference_probe.py`
- `tools/lfm3/ffn_pilot_cases.json`
- `tools/lfm3/ffn_sensitivity.py`
- `tools/lfm3/ffn_q4_compare.py`
- `tools/lfm3/ffn_quality_cases.json`
- `tools/lfm3/ffn_chat_quality.py`
- `tools/lfm3/ffn_w3_recovery.py`
- `tools/lfm3/ffn_recovery_cases.json`
- `tools/lfm3/test_ffn_evaluation.py`
- `tools/lfm3/ffn_parsing_diagnostic.py`
- `tools/lfm3/ffn_prompt_control.py`
- `tools/lfm3/ffn_prompt_control_cases.json`
- `tools/lfm3/ffn_prompt_breadth.py`
- `tools/lfm3/ffn_prompt_breadth_cases.json`
- `tools/lfm3/ffn_prompt_qualification_cases.json`
- `tools/lfm3/ternary/__main__.py`
- `tools/lfm3/ternary/admit.py`
- `tools/lfm3/ternary/contract.py`
- `tools/lfm3/ternary/fixture.py`
- `tools/lfm3/ternary/real_bundle.py`
- `tools/lfm3/ternary/real_gguf.py`
- `tools/lfm3/ternary/scale_derivative.py`
- `tools/lfm3/ternary/real_oracle.py`
- `tools/lfm3/ternary/reference.py`
- `tools/lfm3/ternary/source.py`
- `tools/lfm3/ternary/test_pipeline.py`
- `tools/lfm3/ternary/test_real_gguf.py`
- `tools/lfm3/ternary/test_real_oracle.py`
- `tests/fixtures/lfm3_scale_exchange/.gitattributes`
- `tests/fixtures/lfm3_scale_exchange/parent-manifest.json`
- `tests/fixtures/lfm3_scale_exchange/parent.ptq1`
- `tests/fixtures/lfm3_scale_exchange/derivative.json`
- `scripts/lfm3/run-owned-probe.ps1`
- `scripts/lfm3/run-gguf-cuda.ps1`
- `scripts/lfm3/monitored-job.psm1`
- `scripts/lfm3/test-monitored-job.ps1`
- `candle-examples/examples/lfm3-audio/asr.rs`
- `candle-examples/examples/lfm3-audio/README.md`

## Shared paths and hunk ownership

- `Cargo.lock`
- `candle-transformers/Cargo.toml`
- `candle-transformers/src/models/mod.rs`
- `candle-transformers/src/models/lfm2.rs`
- `candle-transformers/src/models/lfm2/cache.rs`
- `candle-transformers/src/models/lfm2/model.rs`
- `docs/FORK_OVERLAYS.md`
- `docs/lfm2-vl/STATUS.md`
- `docs/lfm2-vl/TODO.md`
- `scripts/verify-fork-overlays.sh`
- `scripts/tests/test-verify-fork-overlays.sh`
- `summary_bank.json`

This overlay owns only the RustFFT direct dependency edge, new model registry
entries and LFM3 routing/ownership additions. Existing security pins, behavior,
source identities and all released evidence remain independently owned.
The feature-only LFM2 body and private uncached window mask serve the released
audio encoder; ordinary LFM2 constructors and cache defaults are unchanged.

---
AI-edited: 2026-10-28 | agent=Codex/root | task=lfm3-audio | change=register independent native audio source ownership
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-admission | change=register the checkpoint admission and shared shard scanner
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-loader | change=register the real checkpoint loader and independent packed projection
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=register the independent bundle exporter
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-bundle-run-proof | change=register the independent CPU bundle verifier and controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-gguf-baseline | change=register the unchanged GGUF exporter and controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-native-gguf-admission | change=register the native single-w3 GGUF loader
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-reproduction | change=register the bounded GGUF CUDA runner and fixture controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-scale-derivative | change=register the Python exporter and native admission owner
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange | change=register the shared Python and Rust recovery fixture
AI-edited: 2026-12-20T19:32:43Z | agent=Codex/root | task=d1-2b-native | change=record Windows text decision qualification and quality gate
AI-edited: 2026-12-20T21:03:11Z | agent=Codex/root | task=d1-2b-staged-bf16 | change=bind staged decision and BF16 proof; retain independent evaluation gate
