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

**Next:** Build a bounded Candle and pinned-reference runner for layer-0 Gated
DeltaNet. Verify locally supplied shards 31–33 against their declared
whole-file SHA-256s, extract only the nine named BF16 ranges and bind their
readback digests. Reuse the released layer geometry and the five-row plan.
Compare the same-weight FP32 intermediates, BF16 outputs and both caches for
prefill, cached 3+1+1 and reset under predeclared tolerances. Record the
largest error, converted weights, workspace, peak RAM and process cleanup.
Done when the exact inputs and passing CPU result are reproducible. Keep
whole-model, CUDA, vision and MTP runs in their own gates.

**Then:** Measure active-expert conversion before choosing a bounded cache
or packed kernel. After same-weight CPU component comparisons pass, build a
complete CPU quantized loader (Q8 before Q6/Q4 experiments). Record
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
AI-edited: 2026-12-04T04:27:16-05:00 | agent=Codex/root | task=docs | change=select first real-weight Gated DeltaNet CPU proof
