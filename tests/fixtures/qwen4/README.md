# Qwen4 model-free fixtures

These fixtures contain pinned metadata and integer constants, expected n-gram
row IDs, and tiny synthetic layer tensors. They contain no released
floating-point checkpoint weights.

- `checkpoint-config.json` is the exact pinned publisher config.
- `checkpoint-ple-constants.json` records the three small I64 buffers read from
  the actual checkpoint, including tensor names, shapes and payload digests.
- `ngram-golden.json` is generated independently from pinned Transformers
  helpers, with two EOS-history formulations and chunk/reset controls. Its
  provenance includes the generating script's exact digest. Comparing it with
  the checkpoint buffers is a separate test, not a premise used to generate it.
- `ple-layer-golden.json` contains FP32 and BF16 traces for grouped RMSNorm,
  gated residual, and PLE projection through dilated convolution. Seven tokens
  cover EOS, full prefill, `3+1+3` cached chunks and reset followed by `2+1`.
  The table and all learned weights are synthetic. The Windows Rust tests
  write two tiny BF16 Safetensors shards from the fixture and exercise the
  production reader.
- `moe-golden.json` contains synthetic FP32 and BF16 traces from the pinned
  Transformers router and routed/shared block. Both renormalization settings
  exercise five experts, including a cutoff tie produced by BF16 rounding.
  The trace includes an alternate score-ordered sum to catch the wrong
  expert accumulation order.
- `gdn-golden.json` contains a synthetic nine-token FP32 and BF16 trace for
  Gated DeltaNet with two key heads, four value heads and separate cache
  snapshots. It covers full prefill, `3+1+4+1` cached chunks and reset
  followed by `2+1`. The output gate has independent sigmoid and SiLU
  controls. [Regeneration](../../../docs/qwen4/SOURCES.md#cpu-gated-deltanet-fixture).

Use the commands in [Qwen4 status](../../../docs/qwen4/STATUS.md). Compare the
regenerated file byte-for-byte with `ngram-golden.json`. LF checkout attributes
protect these exact bytes on Windows. Rust tests are in
`candle-transformers/src/models/qwen4/ngram_tests.rs`; the current status must
state whether those tests have actually run on the target environment.

The layer fixture can be regenerated on CPU using the two pinned source files
listed in [Qwen4 sources](../../../docs/qwen4/SOURCES.md#cpu-layer-fixture).
The exporter verifies both source digests, extracts the required definitions
and asserts agreement between Transformers and vLLM residual mix and combine.

The exact-integer proof covers one logical unpadded sequence at a time. Packed
request IDs and padding-mask normalization are not implemented by this helper.
Empty input is explicitly rejected. Generation stop248046 must not reset PLE
history; the hash EOS is248044. Boundary padding uses EOS, not token0.
