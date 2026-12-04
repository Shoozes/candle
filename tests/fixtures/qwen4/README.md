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

- `qsa-golden.json` traces CPU QSA in FP32 and BF16. The diagnostic case
  records intermediate tensors and cache state. The case with the released
  head geometry compares scores and exact KV indices for the same 15 tokens.

- `attention-golden.json` exercises true selection with FP32 and BF16
  additive-mask references and distinct excluded values. The main geometry
  is 16 query / 2 KV heads × 256, with a separate 4 / 1 × 128 indexer.
- `model-golden.json` contains every logit plus greedy IDs, intermediate
  samples and cache traces for the four-layer synthetic CPU text graph.
  The exporter can write the small Safetensors checkpoint for offline
  Rust load/reload verification. The tiny vocabulary uses 64 synthetic IDs.
- `tokenizer-golden.json` contains ten frozen text conversations, options
  and exact prompt IDs, including the 36-ID publisher README witness.
  The asset-backed Rust test compares every ID in the same ten cases.
  [Offline regeneration](../../../docs/qwen4/SOURCES.md#cpu-tokenizer-fixture).

Regenerate each golden into a separate output file and compare it
byte-for-byte with its matching JSON. LF checkout attributes preserve the
fixture bytes on Windows.

| Golden | Regeneration | Rust coverage |
| --- | --- | --- |
| `ngram-golden.json` | [n-gram oracle](../../../docs/qwen4/STATUS.md#reproduction) | [ngram tests](../../../candle-transformers/src/models/qwen4/ngram_tests.rs) |
| `ple-layer-golden.json` | [PLE layer oracle](../../../docs/qwen4/SOURCES.md#cpu-layer-fixture) | [PLE layer tests](../../../candle-transformers/src/models/qwen4/ple_tests.rs) |
| `moe-golden.json` | [MoE oracle](../../../docs/qwen4/SOURCES.md#cpu-moe-fixture) | [MoE tests](../../../candle-transformers/src/models/qwen4/moe_tests.rs) |
| `gdn-golden.json` | [GDN oracle](../../../docs/qwen4/SOURCES.md#cpu-gated-deltanet-fixture) | [GDN tests](../../../candle-transformers/src/models/qwen4/gdn_tests.rs) |
| `qsa-golden.json` | [QSA oracle](../../../docs/qwen4/SOURCES.md#cpu-qsa-fixture) | [QSA tests](../../../candle-transformers/src/models/qwen4/qsa_tests.rs) |
| `attention-golden.json` | [selected-attention oracle](../../../docs/qwen4/SOURCES.md#cpu-selected-attention-and-tiny-text-graph) | [attention tests](../../../candle-transformers/src/models/qwen4/attention_tests.rs) |
| `model-golden.json` | [tiny model oracle](../../../docs/qwen4/SOURCES.md#cpu-selected-attention-and-tiny-text-graph) | [model tests](../../../candle-transformers/src/models/qwen4/model_tests.rs) |
| `tokenizer-golden.json` | [tokenizer oracle](../../../docs/qwen4/SOURCES.md#cpu-tokenizer-fixture) | [tokenizer tests](../../../candle-transformers/src/models/qwen4/tokenizer_tests.rs) |

See [executed evidence](../../../docs/qwen4/STATUS.md#executed-evidence)
for the runtime, test results and scope of each proof.

The exact-integer proof covers one logical unpadded sequence at a time. Packed
request IDs and padding-mask normalization are not implemented by this helper.
Empty input is explicitly rejected. Generation stop248046 must not reset PLE
history; the hash EOS is248044. Boundary padding uses EOS, not token0.
