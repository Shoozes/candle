# Qwen4 discoveries and regression obligations

Load this file before repeating architecture or compression experiments.
Each entry distinguishes local proof from inspected external implementation.
The [source map](upstream-reuse.json) identifies exact upstream files/commits;
the [status](STATUS.md) states which Candle behavior is actually qualified.

| Finding | Context and evidence | Consequence / retained test |
| --- | --- | --- |
| Hash constants require exact I64 | All 35 values were read from the pinned checkpoint; derived helper values match | Never route them through F32. Fixture includes a deliberately wrong F32-cast control |
| PLE EOS differs from generation-stop inventory | Text config hash EOS is 248044; generation may also stop on 248046 | Current EOS sees preceding history; only later tokens reset. Test both IDs, consecutive EOS, split chunks and explicit reset |
| PLE layer IDs are one-indexed | Checkpoint `[2]` maps to decoder index1, PLE ordinal0 | Ordinal affects constants; retain hypothetical ordinal1 negative control |
| Padding rows are not legal lookup results | 160003086 logical rows versus160003584 physical rows | Reject all498 padded rows, including the first; test u64 overflow and every shard boundary |
| Tensor order is not numeric shard order | Real shard2's data start differs from `2 * shard_bytes` because lexical names interleave10/11 | Use numeric shard IDs with actual header offsets; never reconstruct physical offsets from name order |
| Huge table does not imply huge per-token payload | PLE holds40,960,917,504 BF16 bytes;16 selected rows total4096 bytes | Add bounded lazy row access and explicit cache metrics. No speed/RSS claim until measured |
| Qwen4 normalization is not one uniform RMSNorm | Pinned HF: grouped norms use FP32 `(1+w)`; GDN gated norm uses direct weight | Keep distinct APIs/fixtures and preserve cast order; MLX folding may change low-precision rounding |
| QSA must select keys in the test | llama.cpp's model fixture deliberately uses top_k131072; some backend tests use prerelease GQA12 | Tiny selection budget plus actualGQA8 fixtures must exceed budget and compare selected attention |
| Compression needs raw unrotated indexer keys | Pinned HF/SGLang eager reference averages complete groups in FP32 before cast/norm/group-start RoPE | Do not pool already-rotated keys. Keep unfinished tail and raw cache independently testable |
| Zero PLE convolution can hide a missing implementation | Inspected official reference test randomizes convolution weights | Use nonzero convolution fixtures before claiming full PLE parity |
| Cache bugs are model errors | vLLM44693d51 fixes speculative raw-key ring overwrite; SGLangfaa190e2 fixes padded verify-row state corruption | Preserve rejected-draft rollback and padded-row isolation tests when adding MTP/batching |
| A compatibility chat template is not token-ID parity | Official tokenizer README and source distinguish literal protocol-looking user text | Preserve exact tokenizer IDs, not only rendered prompt text |
| Existing Exp graph does not prove official auto-loading | Pinned MLX lacks the new model-type alias; vLLM recipe names dedicated images | Adapt architecture deliberately and verify actual config/tensor prefixes; do not copy release claims |
| Cross-platform text conversion can invalidate proof hashes | Source review caught Python newline output and Git autocrlf effects | Scoped LF attributes, byte writes and exact output-digest replay are required |
| Reproduction must preserve earlier evidence | Review caught unconditional constants/output replacement | Complete cached fetch uses no network; mismatched cache/output fails and leaves prior bytes intact |

## Tiny CPU integration findings

- Candle CPU ReLU can mask a NaN from the QSA dot product. Check raw scores
  and newly formed cache state before committing. The direct QSA regression
  covers NaN, Inf and finite-input overflow with exact continuation controls.
- A successful layer can precede a later refusal. Restore GDN convolution
  and recurrent tensors, main KV, QSA pool and tail, and PLE history and
  convolution as one session transaction through logits. PLE I/O counters
  record reads that happened even when logical state rolls back.
- Construct the reference RoPE module after casting synthetic weights.
  A module-wide BF16 cast also rounds its nonpersistent inverse-frequency
  buffer, which changed the actual layer-3 attention input and logits in
  the first oracle. The corrected oracle retains FP32 inverse frequencies
  and passes the original tolerance.
- The original released MoE path implied 4,026,531,840 bytes (3.75 GiB) of
  FP32 conversion output per single-token decode step at its two-projection
  conversion boundary (40 layers × 8 experts × 3 × 512 × 2048 × 4 bytes).
  Q4-4 measures conversion and residency separately before selecting an
  expert cache or kernel. This figure is calculated conversion volume.

- The layer-39 prefill discrepancy started in BF16 expert gate/up reduction.
  An expert's assigned row count determines its reduction block size. The
  ordered reducer shared with GDN restored parity and left only down weights
  to convert. The [layer-39 receipt](STATUS.md#released-layer-39-routedshared-moe-cpu-qualification)
  records conversion, logical residency and Job memory separately.

- Compare ordered router IDs as well as expert membership. The connected
  BF16 comparison sorted each selected row. Its raw trace shows an order-only
  change at layer 0, prefill position 1, before the first prefill membership
  change. Record cutoff scores and normalized weights to distinguish ordering
  from a change in which expert executes. Compare Candle and the publisher on
  the same chunk schedule. The publisher's two schedules produce different
  logits on the six-token window.
  [Connected trace receipt](D:/Compact_Evidence/candle/runs/qwen4-released-cpu-trace-20261204/closeout.json).

- A top-token regression can survive restoration of the first changed expert.
  The split trace still chose 3296 after expert 204 returned. The pinned
  publisher LM head reproduced the wrong winner on Candle's final hidden
  state. Replaying identical early MoE inputs then exposed separate shared and
  routed projection rounding errors. Keep the top-token gate and exact reset
  in addition to router and component checks.
  [Windows BF16 parity receipt](D:/Compact_Evidence/candle/runs/qwen4-split-prefill-repair-20261204/closeout.json).

- Short indexed-attention sequences can select the same keys and produce
  the same context yet have different BF16 output projections. At decoder
  index 3, compare Q/gate, K, V and output projection on identical input and
  weights before investigating the selector or softmax. The publisher's FP32
  reduction order reproduced every projection byte. Higher precision alone
  changed the result. The layer-3-only control corrects that boundary while
  later stages retain their own residual errors. [Windows CPU localization receipt](D:/Compact_Evidence/candle/runs/qwen4-full-logit-localization-20261204/closeout.json).

- Compare both pieces of the causal Gated DeltaNet cache independently.
  At layer 4 the decode input was exact, but either state substitution
  alone left a mismatch. Feed both publisher states to separate recurrence
  arithmetic from upstream cache construction. At layer 7, matching the
  preceding visible row isolated a second output-projection discrepancy
  on an exact gated activation. Whole-vocabulary effects belong to the
  connected controls. [Windows CPU cache and attention receipt](D:/Compact_Evidence/candle/runs/qwen4-cache-attention-20261204/closeout.json).

- Matching selection IDs leaves projection values and cached keys and values
  to check. Full tensors moved the first causal layer-15 mismatch to the
  layer-14 prefix mix-down. Fixing an earlier row can improve its logits and
  change a later top token. Keep both frozen schedules, naturally computed
  caches and complete-logit checks together. [Windows layer-15 receipt](D:/Compact_Evidence/candle/runs/qwen4-layer15-prefill-20261205/closeout.json).

## Rejected assumptions

Do not alias this checkpoint to the dense Qwen3.5 graph. Do not claim CUDA
qualification from moving projection tensors to a GPU while unmeasured state
operations remain on the host. Do not treat short below-budget attention tests
as sparse-selection proof. Do not equate top-k active parameters with resident
storage. Do not treat an arbitrary PTQ1/PQ2 export as a quality-preserving Bonsai
conversion. None of those assumptions has local supporting model evidence.

## Recording the next result

Add findings with the source/model revision, backend/dtype, input/context shape,
command or fixture, observed outcome, failure condition, and the next test that
would change the conclusion. Negative results remain searchable. Keep raw run
artifacts out of the source tree and link their exact receipts from status.
Do not replace a historical receipt with a later source label.

---
AI-edited: 2026-12-05T02:20:59-05:00 | agent=Codex/root | task=qwen4-layer15-prefill | change=record focused arithmetic and frozen CPU results
