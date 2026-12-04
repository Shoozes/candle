# Qwen4 implementation queue

The goal is correct Candle inference for the selected Qwen4-35B-A3B checkpoint,
followed by measured backend and low-bit profiles. Ternary training/conversion
is a later experiment against an established teacher and runtime baseline.
The [status](STATUS.md) is authoritative for completed evidence; source work
must not be reported as native qualification.

## Q4-3: Tiny complete CPU model and tokenizer

Complete. [Q4-3 evidence](STATUS.md#q4-3-tiny-cpu-text-graph-and-native-tokenizer)
covers QSA numeric refusal, selected FP32/BF16 attention, the four-layer
synthetic graph, checkpoint reload and whole-session rollback. Native
tokenization separately matches all ten pinned prompt-ID cases.

## Q4-4: Released checkpoint and CPU/GPU profiles

**Task:** Qualify real checkpoint execution and ordinary quantized CPU/CUDA
profiles; qualify other advertised GPU backends independently.

**Why:** Tiny-model correctness does not prove complete tensor coverage,
real-weight precision, memory residency or device execution.

**Done:** The [offline inventory](STATUS.md#released-checkpoint-tensor-inventory)
accounts for every pinned tensor and defines the first CPU comparison.

**Done:** The pinned [layer-0 Gated DeltaNet CPU probe](STATUS.md#released-layer-0-gated-deltanet-cpu-qualification)
passed same-weight prefill, cached decode and reset with authenticated BF16
weights and verified runtime cleanup.

**Done:** The [layer-39 routed/shared MoE CPU probe](STATUS.md#released-layer-39-routedshared-moe-cpu-qualification)
passed exact routing and routed/merged BF16 parity for prefill and decode.
Its receipt binds the selected weights, conversion timing, residency and
peak Job memory.

**Done:** The [layer-39 indexed-attention CPU probe](STATUS.md#released-layer-39-indexed-attention-cpu-qualification)
matched selected IDs, outputs and both caches across prefill, cached decode
and reset. The released-budget short prefix and eight-token selection
diagnostic have distinct recorded results.

**Next:** Measure the remaining active down-projection conversion in an
optimized CPU build against the authenticated layer-39 MoE packet. Replay
cold, warm and changed-expert cases. Done when exact routing and the
qualified BF16 output bounds hold, and separate conversion time, bytes and
peak Job memory show whether a bounded cache or packed kernel is justified.

**Then:** Build a complete CPU quantized loader (Q8 before Q6/Q4 experiments). Record
dequantization and scale rules per tensor role. Compare full logits and named
intermediates, chunk/reset behavior and tokenizer IDs against pinned references.
Then port device operations and replay the same fixtures on CUDA. Use llama.cpp
indexer/attention kernels and tests as references where their shape contracts
match. Identify host operations and transfers explicitly; a hybrid profile is
not a fully device-resident profile. Metal has its own hardware gate.

Keep PLE table storage, expert residency, KV/recurrent caches and workspace in
separate memory measurements. Measure cold and warm table access, prefill and
decode separately. The full 113.65 GB BF16 payload cannot be assumed resident on
the operator's 64 GB host / 24 GB GPU: use bounded component proofs and explicit
mapped/offloaded profiles, or an admitted larger-memory reference environment.
Vision and MTP each require their own fixtures and cannot be silently skipped
while claiming complete model support. MTP adds rollback and cache-commit tests.

**Done When:** Every claimed backend/format/input profile has reproducible
numerical, lifecycle and memory receipts on its named hardware, plus explicit
unsupported cases. CPU/GPU parity and task quality are separate recorded gates.

## Q4-5: Compression and Bonsai-style experiments

**Task:** Find a measured size/speed/quality frontier, then test training-assisted
ternary weights for selected roles.

**Why:** A format conversion changes storage; it does not recover information
discarded by ternarization. Existing Bonsai format kernels do not make an
arbitrary Qwen4 checkpoint a trained Bonsai model.

**How:** Freeze evaluation prompts, teacher outputs/logits, calibration/training
splits and quality tolerances first. Compare Q8/Q6/Q4 and selective lower-bit
profiles. Keep hash constants exact I64. Initially retain router, indexer,
norms, residual gates and state-sensitive coefficients at baseline precision.
Measure expert projections and PLE embedding rows independently: the latter are
lookups, not dense matmul work. Trial one projection/expert family, then one
layer, before an all-layer ternary candidate. Preserve rotation/scaling metadata
where the chosen trained representation requires it. Export, reopen, compare
tensor values, run CPU parity, then packed CUDA parity. Evaluate recovery
training or distillation in GenUni through source-bound artifacts and clean
contracts; Candle remains independently usable.

**Done When:** Each promoted candidate has exact source lineage, packing/readback
proof, backend parity, held-out quality, effective bits per weight, disk size,
peak RAM/VRAM, throughput and context bounds. A smaller file with worse latency
or lost capability is recorded as a tradeoff, not declared a win. A ternary
result is never labeled one-bit storage without accounting for three states,
scales, rotations, retained higher-precision tensors and container overhead.

---
AI-edited: 2026-12-04T06:08:31-05:00 | agent=Codex/root | task=docs | change=close released attention and select the optimized MoE follow-up
