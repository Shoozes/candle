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

### Matched-input CPU localization at `4c3d7274`

Full-tensor comparison exposed the first prefill difference at decoder index 3
indexed attention. The Q/gate projection rounds differently on identical BF16
input and weights. Its mismatch counts were 13 for the five-row chunk and 8
then 5 for the three- and two-row chunks. The selected keys, attention
context and gated input to `o_proj` were bit-exact. The output projection
independently differed at 8, 5 and 3 values on that shared gated input.
The existing ordered reducer matched all Q/gate, K, V and output projection
bytes for every frozen chunk. A high-precision dot control still differed from
the publisher. [Windows CPU localization receipt](D:/Compact_Evidence/candle/runs/qwen4-full-logit-localization-20261204/closeout.json).

Fresh optimized Windows CPU runs reproduced the published logits. All six
top tokens, the layer-0 cache witness, and bit-exact cache and logit reset
passed on both schedules. The layer-3-only projection control made that mixer
exact on both schedules and kept the six top tokens, reset and witness.
Maximum whole-vocabulary error fell from 0.625 to 0.4375 on `5+1` and
rose from 0.451171875 to 0.5625 on `3+2+1`. The split decode error
increased, so the control stays in scratch. On the published base, the
first visible decode difference is the layer 4 Gated DeltaNet output.
Replaying with the same publisher input and prior convolution and recurrent
state restored that output on both schedules. At split position 1 the
layer-3 control still diverged at layer 7 indexed attention. Its current row
input was exact and the preceding causal row differed.

### Cache and indexed-attention controls at `4c3d7274`

Layer 4 decode used the same BF16 input on both schedules. With native
cache, 1,151 output values differed. Replacing only the convolution cache
left 867 differences, and replacing only the recurrent state left 1,081.
Replacing both restored an exact mixer output. The prefill convolution
cache differs only in its newest row.

At split position 1, replaying the preceding publisher row made layer 7's
attention context and gated activation exact. The mixer difference fell
from 119 values to one. Providing both visible publisher rows also left
one output-projection difference on exact gated input. The ordered
projection matched every value across the three-row chunk.

The connected diagnostics substituted one boundary at a time. Swapping
both layer-4 states reduced position-5 logit error from 0.3984375 to 0.25
on `3+2+1`. On `5+1` that error stayed at 0.625. Substituting only the
publisher layer-7 mixer row reduced the split position-1 error from
0.451171875 to 0.09375, raised the schedule maximum to 0.578125, and
changed the fifth top token from 198 to 3296. Both interventions preserved
the layer-0 witness and bit-exact cache and logit reset within the 5 GiB cap.
The forced-state and forced-output controls stay in scratch. After the
layer-4 substitution, `5+1` decode first diverges again at layer 5. Its
input is exact and 1,197 mixer values differ. [Windows CPU cache and attention receipt](D:/Compact_Evidence/candle/runs/qwen4-cache-attention-20261204/closeout.json).

### Layer-15 Windows CPU probe

The retained layer-12 candidate preserves all six top tokens and exact reset.
Its split peak, 0.46875 at zero-based position 3, exceeds 0.451171875.
Full tensors located an earlier layer-14 prefill mix-down discrepancy.
One reduced value changed 118 mixed input values in the first chunk.
Publisher-order mix-down removes that discrepancy. The same ordering on
layer-15 Q/gate, key and value projections makes the mixer exact on
publisher inputs and cache. All 4,102 selection IDs already matched for
the affected chunk. [Windows layer-15 receipt](D:/Compact_Evidence/candle/runs/qwen4-layer15-prefill-20261205/closeout.json).

`5+1` peak 0.59375, fifth token 3296. `3+2+1` peak 0.75, fifth token 3296. The combined repair made layer 15 exact for the affected split chunk and reduced position-3 error to 0.09375.
The layer-14-only control returned `5+1` peak 0.5625, fifth token 198. `3+2+1` peak 0.46875, fifth token 198.
Both experiments preserved the layer-0 witness and exact reset.
The experimental runtime patches stay in scratch while the frozen CPU gate is open.

### Qualified Windows CPU profiles

**Done locally:** The arithmetic/storage repair reproduced the accepted BF16
profile byte-for-byte and executed 40 native packed shared-down matmuls per
Q8 forward. Both Q8 schedules reset exactly. The Q8 split error is 0.59375
against the tie-normalized publisher, above the 0.451171875 BF16 ceiling.
Keep this as a staged-weight Q8 comparison. [Windows receipt](D:/Compact_Evidence/candle/runs/qwen4-q8-arithmetic-20261205/closeout.json).

The current layer-22 matched-input gate is reproduced. See the
[accepted BF16, layer-14-only and layer-22/23 source bindings](D:/Compact_Evidence/candle/runs/qwen4-q8-arithmetic-20261205/lineage.json)
for exact trees, patch hashes, replay commands and the two publisher
reference policies.

**Done locally:** The BF16 six-token CPU gate passed on the sealed
candidate. The layer-29 attention mix and independent layer-15 tail
now match the publisher on the tested inputs. Layers 17 and 13 fixed
the next routed-down and cached-query boundaries. Peaks were 0.25 for
`5+1` and 0.375 for `3+2+1`. Both produced all six IDs with 198 fifth and
exact witness and reset. In the split it wins a logit tie with 3296.
The local working candidate includes the prior Q8 dispatch and GGUF PLE
changes. Its BF16 replay matched the sealed candidate byte-for-byte.
[Windows BF16 and local integration receipt](D:/Compact_Evidence/candle/runs/qwen4-layer29-split-tail-20261205/composed-closeout.json).

**Done locally:** The Windows BF16 `qwen4` example generates text in a
32-position profile. The pinned checkpoint emitted EOS naturally, and
reset reproduced every generation decision and the answer exactly.
A 31-token prompt plus one result was admitted, and a 33-position request
was refused before opening shards.
[Generation receipt](D:/Compact_Evidence/candle/runs/qwen4-prompt-cpu-20261205/closeout.json).

**Done locally:** The Windows CPU prompt path admitted the pinned layer-39
shared-down package, verified the resident Q8_0 bytes and dispatched one
native matmul per forward. The text and EOS matched the BF16 prompt at all
three decisions. Maximum absolute logit error was 0.125. The same-size
tampered package failed before shard access.
[Windows receipt](D:/Compact_Evidence/candle/runs/qwen4-persisted-shared-down-20261205/closeout.json).

**Done locally:** The Qwen4-Exp CPU reader admits the split directory, binds
the zero-based PLE layer and convolution geometry, and decodes only requested
IQ4_NL rows. Synthetic split tests verify request order, repeated reads,
padding and byte limits, missing-part and truncated-table refusal, and
recovery after an invalid row. Four rows from the released GGUF matched the
pinned scalar decoder byte-for-byte.
[Windows reader verification](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-directory-20261205/verification.json).

**Done locally:** The IQ4_NL reader now feeds the CPU PLE forward path.
With the same tiny table, FP32 and BF16 layers matched the independent
dense control exactly on prefill and cached decode. An over-budget row
request preserved hash and convolution state. Both dtypes reset exactly.
The FP32 fixture detects an early BF16 conversion.
[Windows PLE forward verification](D:/Compact_Evidence/candle/runs/qwen4-packed-ple-forward-20261205/verification.json).

**Done:** All three Q4_K_M parts passed full SHA-256. The four reference
IQ4_NL ranges and six PLE weight ranges are bound to those exact files.
Candle reproduced the four FP32 rows from the full split on Windows CPU.
[Split authentication](D:/Compact_Evidence/candle/runs/qwen4-q4km-split-intake-20261205/verified-split.json)
and [PLE range proof](D:/Compact_Evidence/candle/runs/qwen4-q4km-split-intake-20261205/verified-ple-ranges.json).

**Done locally:** The released layer-1 GGUF PLE path kept both projections
packed, matched the pinned ggml CPU component through prefill and cached
decode, and replayed `5+1` bit-for-bit after reset.
[Windows component proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-weights-20261205/verification.json).

**Done locally:** The released token embedding, zero-based layer-0
Gated DeltaNet and attention residual pass the pinned ggml CPU replay.
The six embeddings, mixer outputs, convolution snapshots and connected
attention residuals match exactly. Both connected caches replay
bit-for-bit after reset.
[Windows layer-0 proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-gdn-20261205/verification.json).

**Done locally:** Layer-0 routed and shared experts feed the connected
layer-1 PLE path on Windows CPU. The six-token replay matched the pinned
ggml routing order, passed the residual comparison and reset exactly.
Selected Q4_K expert bytes are bounded per chunk. Expert and PLE
budget refusals preserve the existing sequence state.
[Windows prefix proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-moe-20261205/verification.json).

**Done locally:** The packed Gated DeltaNet and MoE
loaders now run zero-based layers 1 and 2 after PLE. Each block owns its
convolution and recurrent state. An identical-input replay matched both
attention outputs and convolution caches bit-for-bit. The connected replay
retained ordered routing and exact reset. The first connected trace
recorded the remaining differences before the fixes below.
[Windows recurrent prefix receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-recurrent-20261205/verification.json).

**Done locally:** GGUF PLE now uses ggml's FP64 reduction of FP32
squares and products, returning FP32 after each reduction. The
identical-input replay matches through convolution normalization. With
only Candle's layer-0 FFN residual substituted, pinned ggml reproduces
the five BF16 rounding changes that remain after this repair.
[Windows PLE and layer-0 trace](D:/Compact_Evidence/candle/runs/qwen4-gguf-ple-bridge-20261205/verification.json).

**Done locally:** The GGUF BF16 hyper-connection projection now follows
ggml's horizontal dot reduction and matches all 1,560 layer-0 outputs.
The resulting FFN input, router logits, probabilities, ordered selections
and 48 router weights match on the same six rows.
[Windows BF16 and routing receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-bf16-fold-20261205/verification.json).

**Done locally:** Generic Q4_K CPU dot products and ggml SiLU reproduce
the pinned layer-0 routed gate, up, activation, down, weighting and sum
bit-for-bit. With the same SiLU in GGUF PLE and the hyper-connection,
the connected `6`, `5+1` and `3+2+1` schedules pass at the layer-3
entrance. The maximum absolute error is `4.7683716e-7`, with exact
routing, cache reset and budget-refusal recovery.
[Windows CPU parity receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-routed-20261205/verification.json).

**Done:** The first GGUF QSA block runs at layer 3 on Windows CPU.
The three frozen schedules match pinned ggml at the attention and FFN
residuals, with separate KV and index caches, exact reset and context
refusal. A model-free bounded-selection control covers an older pool
falling outside the token budget.
[Windows QSA proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-20261205/verification.json).

**Done locally:** The eight-block Q4_K_M prefix matched pinned ggml
through layers 4–7 for `6`, `5+1`, and `3+2+1`. The residuals were
bit-exact, the ordered routing and weights matched, and cache reset
and continuation after a layer-7 expert-budget refusal were exact.
[Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205/verification.json).

**Next GGUF batch:** Extend the prefix through recurrent layers 8–10
and indexed attention at layer 11. Authenticate the weight spans against
the [pinned topology](D:/Compact_Evidence/candle/runs/qwen4-gguf-moe-20261205/text-topology.json).
Under the 5 GiB Windows CPU Job cap, repeat the same three schedules
against pinned ggml. Done when the new per-layer residuals and ordered
routing pass their existing gates, and reset and refusal recovery
preserve the checked caches exactly. If residuals diverge, compare the
first mismatching operation on identical inputs before changing the
arithmetic. Whole-model logits, CUDA, vision and MTP have separate gates.

### GGUF attention precision

**Verified on Windows CPU:** Match pinned ggml RoPE rounding and masked reduction.
Layer-27 parity, all final logits at 30 tokens, six-token logits and exact
reset pass under 5 GiB with the local PLE repair. [Windows CPU proof](D:/Compact_Evidence/candle/runs/qwen4-long-prompt-parity-20261205/qsa-fix/verification.json).

### Next CPU batch: Bind full GGUF source

Isolate the full decoder and PLE changes on the published base. Done when
a reviewed CPU source candidate reproduces six- and 30-token logits,
routing and exact reset under 5 GiB. Keep CUDA on hold. Use fresh quality
cases for any new compression candidate.

### Follow-on gates

Prompt qualification uses an exclusive, complete logits capture. The Windows
gate checks early collision refusal, failed-run cleanup, a racing writer,
and exact readback and reset on the pinned packed layer.
[Capture and reset receipt](D:/Compact_Evidence/candle/runs/qwen4-logit-record-closeout-20261205/capture-proof.json).

Extend persisted Q8 CPU proof only after selecting a layer set and pinning
its package identity. Compare multiple prompt decisions against the BF16
profile, including context boundaries and exact reset. Use the recorded
shard load, prefill and decode costs for a separate context expansion.
Evaluate Q6 and Q4 after the Q8 CPU baseline.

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
AI-edited: 2026-12-05T22:03:48-05:00 | agent=Codex/root | task=docs | change=record Qwen4 GGUF attention parity scope
