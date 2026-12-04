# Qwen4 implementation queue

The goal is correct Candle inference for the selected Qwen4-35B-A3B checkpoint,
followed by measured backend and low-bit profiles. Ternary training/conversion
is a later experiment against an established teacher and runtime baseline.
The [status](STATUS.md) is authoritative for completed evidence; source work
must not be reported as native qualification.

## Q4-3: Tiny complete CPU model and tokenizer

The published CPU foundation covers integer PLE indexing, bounded BF16 row
reads, PLE and gated residual math, routed/shared MoE and Gated DeltaNet.
See [published component evidence](STATUS.md#executed-evidence).

The standalone CPU QSA indexer passed FP32 and BF16 parity on Windows.
[Evidence and scope](STATUS.md#executed-evidence).

The vocabulary and ten exact prompt ID cases passed the
[offline tokenizer proof](STATUS.md#executed-evidence).

1. **Assemble and prove the tiny CPU text model.** Start with four layers and
   reuse the qualified gated
   residual, PLE, routed/shared MoE and GDN components. Exercise selected
   attention with the actual 16 query/2 KV heads and head width 256. Keep
   main KV, pooled keys, raw indexer tail, PLE history and convolution state
   distinct. Compare full logits for prefill and cached decode under frozen
   tolerances, verify reset and save/load, and exercise invalid and padded
   requests against a live-state control. Done when the graph runs end to
   end and the prompt IDs agree exactly with the official encoder.

## Q4-4: Released checkpoint and CPU/GPU profiles

**Task:** Qualify real checkpoint execution and ordinary quantized CPU/CUDA
profiles; qualify other advertised GPU backends independently.

**Why:** Tiny-model correctness does not prove complete tensor coverage,
real-weight precision, memory residency or device execution.

**How:** Inventory every tensor with an explicit text/vision/MTP scope. Admit
source files by size/hash and reject missing or unused required tensors. Use
bounded probes before long generation. Establish same-weight CPU comparisons,
then a complete CPU quantized loader (Q8 before Q6/Q4 experiments). Record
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
AI-edited: 2026-12-04T03:12:31-05:00 | agent=Codex/root | task=docs | change=close tokenizer and select tiny text graph
