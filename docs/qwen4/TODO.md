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

**Done:** The [optimized layer-39 down profile](STATUS.md#optimized-layer-39-moe-down-projection-profile)
passed the frozen routing and BF16 checks for cold, warm and changed-expert
prefill and warm decode. Conversion remained about one quarter of routed
time, including 144 MiB of repeated FP32 materialization in warm prefill.

**Done:** The [direct BF16 layer-39 down projection](STATUS.md#direct-bf16-layer-39-moe-down-projection)
preserved exact routing and bit-exact routed and merged output. It eliminated
FP32 down-weight conversion and improved routed latency across all four cases.
Peak Job memory stayed near the baseline.

**Done:** The [bounded Q8 CPU loader slice](STATUS.md#bounded-q8-cpu-loader-slice)
covers the full text role policy and one packed projection fixture with
exact I64, a validated BF16 router and dequantized-reference parity.

**Done:** The [released layer-39 shared down replay](STATUS.md#released-layer-39-shared-expert-q8-cpu-replay)
reopened the packed Q8_0 weight and retained tensors byte-for-byte on two CPU
runs. Packed-versus-dense Q8 parity passed and the BF16 error was measured
on the same F32 activations.

**Done:** The [connected Q8 shared branch](STATUS.md#connected-layer-39-q8-shared-expert-cpu-branch)
kept routed IDs, routed outputs and the shared gate exact. The released
prefill and decode each used native packed CPU execution and recorded
gated and merged error against the BF16 route.

**Done:** The [one-branch packed CPU session](STATUS.md#one-packed-q8-shared-expert-branch-in-the-tiny-cpu-session)
proved one native dispatch per forward, measured logits against BF16, and
matched full and chunked logits and final caches. Reset reproduced all chunks.

**Done locally:** The [bounded FP32/BF16 numerical refusal](STATUS.md#bounded-cpu-numerical-refusal)
covers non-finite checkpoint values, final projection overflow, rollback
and a valid continuation. Dense and packed CPU fixtures passed.

**Done locally:** The [routed Q8 down family](STATUS.md#released-layer-39-routed-q8-down-projection)
passed native CPU replay for the 36 authenticated layer-39 experts. Full
routing, gate/up and the shared path retained their BF16 baseline. The proof
records packed readback, dequantized parity, BF16 error, timings and residency.

**Done locally:** The [released text admission](STATUS.md#released-text-cpu-admission)
binds all 33 shard pins and a serial six-token memory plan. It authenticated
the three local shards and all 77 retained layer-39 MoE ranges.

**Done locally:** The serial CPU executor opens the pinned shard set, reads
one weight stage at a time and gathers routed expert rows by full-router ID.
The fixture matched the resident model's named stages, logits and caches
for 5+1 and 3+2+1. It also covered rollback and shared Q8 reset replay.
[Native proof](D:/Compact_Evidence/candle/runs/qwen4-serial-executor-20261204/closeout.json).

**Recorded.** All 33 pinned shards passed SHA-256. At `9acea4ba`, BF16 and
shared-down Q8 completed `5+1`, `3+2+1` and reset on Windows CPU. Both
were bit-exact on reset and peaked at 3.04 GiB. BF16 still disagreed with
the publisher's top token at position 4 in both schedules.
[Connected CPU receipt](D:/Compact_Evidence/candle/runs/qwen4-released-cpu-trace-20261204/closeout.json).

**Recorded.** The layer-0 matched-input GDN probe isolated reduction
differences. The recurrence differences stayed within the existing FP32
component tolerances on its five-token fixture.
[Layer-0 localization](D:/Compact_Evidence/candle/runs/qwen4-layer0-gdn-recurrence-20261204/closeout.json).

**Recorded.** The BF16 router cross-replay kept the original `5+1` chunk
sizes at `9acea4ba`. Both routers produced identical 256 BF16 logits on
each shared target input. The rank-8 ties were 118/238 at layer 1 prefill
position 0 and 22/100/119/188 at layer 0 decode position 5. On either
probability vector, Candle's ascending-ID rule chose 118 and 22, while
the pinned PyTorch top-k chose 238 and 100. Peak Job memory was 2.98 GiB
with verified process cleanup.
[Router cross-replay](D:/Compact_Evidence/candle/runs/qwen4-router-cross-replay-20261204/closeout.json).

**Recorded.** Applying Candle's exact-tie rule to the pinned publisher
matched both cutoff choices and all six top tokens on both schedules.
Maximum Candle-to-reference logit error fell from 0.8125 to 0.625 on
`5+1` and from 0.71875 to 0.46875 on `3+2+1`. Reset remained exact.
The first connected difference above the component tolerance is still
in layer 0's recurrent cache. Rechecking the same-input GDN fixture kept
its recurrent error within tolerance.
[Matched tie-policy replay](D:/Compact_Evidence/candle/runs/qwen4-publisher-ascending-ties-20261204/closeout.json).

**Recorded.** The connected layer-0 cache difference follows one BF16 GDN
input element at token 2, feature 732. On identical inputs, both GDN
implementations agree at cache coordinate [2, 121, 60] to within
5.9e-11. Substituting Candle's FP32 grouped RMSNorm mean of squares at
token 2, stream 0 into the publisher makes that cache value bit-exact in
both schedules. The substitution crosses a BF16 rounding midpoint.
[Connected GDN proof](D:/Compact_Evidence/candle/runs/qwen4-connected-gdn-inputs-20261204/terminal.json).

### Verified Windows BF16 CPU checkpoint

The grouped RMSNorm, cached GDN, PLE, hyper-connection and expert arithmetic
repairs preserve the layer-0 witness and exact reset. Both frozen schedules
match all six publisher top tokens and choose token 198 at the fifth position
through normal routing. See the [Windows BF16 parity receipt](D:/Compact_Evidence/candle/runs/qwen4-split-prefill-repair-20261204/closeout.json).
The complete logit comparisons retain errors up to 0.625 on `5+1` and
0.451171875 on `3+2+1`.

### Next CPU batch

Trace the first operation that contributes to the remaining full-logit error
on the retained six tokens. Use matched publisher inputs and the same expert
tie rule. Preserve exact reset, all six top tokens, the cache witness, and
the 5 GiB CPU Job cap. Keep CUDA held.

**Done when** a named boundary reproduces the residual on identical inputs,
a controlled repair or documented numerical disposition closes that boundary,
and fresh connected runs report complete logit error and top-token agreement
for both schedules. Record the numerical acceptance before testing a fresh
prompt. Track weight staging, workspace and transactional cache independently
against the 3 GiB, 512 MiB and 256 MiB reservations.

### Follow-on gates

Use the accepted BF16 run for shared-down Q8 comparison and prompt-to-answer
and practical-context qualification. Evaluate Q6 and Q4 after the Q8 CPU
baseline.

Port the required operations and replay matching fixtures on CUDA after CPU
qualification. Use llama.cpp indexer and attention references where their
shape contracts match. Record host work and transfers explicitly for hybrid
profiles. Metal has its own hardware gate.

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
AI-edited: 2026-12-04T20:40:18-05:00 | agent=Codex/root | task=qwen4-cpu-parity | change=record connected BF16 proof and remaining gate
