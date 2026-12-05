# Candle Fork Current Status

## Product direction record

Decision `SYMBIO-COMPOSITION-2026-11-19` is recorded in
[the existing fork registry](../FORK_OVERLAYS.md#symbio-product-direction),
with the cross-repository rationale owned by GenAce. This documentation-only
clarification selects no implementation task and changes no dependency pin,
frozen proof, execution allowance, release scope, or current capability status.
No native verification or model execution is claimed by this record.

## Current phase and baseline

The [Qwen4 tiny CPU text graph](../qwen4/STATUS.md#q4-3-tiny-cpu-text-graph-and-native-tokenizer)
passed Windows FP32 and BF16 full-logit and rollback checks. Native encoding
matched all ten pinned prompt-ID cases. The released tensors are inventoried.
Released Gated DeltaNet, routed/shared MoE and indexed attention passed their
single-layer Windows CPU probes. The [direct BF16 MoE down projection](../qwen4/STATUS.md#direct-bf16-layer-39-moe-down-projection)
preserved exact parity while improving routed latency. The [bounded Q8 CPU slice](../qwen4/STATUS.md#bounded-q8-cpu-loader-slice)
passed its packed fixture and released projection replay. The [connected layer-39 branch](../qwen4/STATUS.md#connected-layer-39-q8-shared-expert-cpu-branch)
passed native packed dispatch and routing parity. The packed session is
published at `d61ae53e`. Local [numerical refusal](../qwen4/STATUS.md#bounded-cpu-numerical-refusal)
passed on Windows. The [released BF16 CPU profile](../qwen4/STATUS.md#released-text-cpu-admission)
now matches the publisher's top tokens on both frozen schedules.
[The Qwen4 queue](../qwen4/TODO.md#q4-4-released-checkpoint-and-cpugpu-profiles)
owns the connected trace after serial fixture parity and shard admission.

The [LFM2.5-230M preservation baseline](LFM2_230M.md) passed on Windows CPU
for the pinned safetensors and official BF16 GGUF. Each matched its own
same-weight Transformers reference across 131,072 logits, with exact token
IDs and cache replay. The [optimized compression comparison](LFM2_230M.md#windows-cpu-compression-comparison)
is complete. Native packed Q8_0 with F32 activations passed the exact-weight
reference at `3.23e-5` maximum logit error. On eight frozen final cases,
BF16, Q8 and QAD answered two strict tasks correctly, and ordinary Q4
answered zero. All four missed both JSON schema cases. The
[development output-contract comparison](LFM2_230M.md#output-contract-development-study)
reproduced all 16 responses on Windows CPU. Explicit rules raised BF16's
strict score from zero to one, reduced its correct answers from three to two,
and left QAD at one strict pass with three correct answers. Eight new final
cases are frozen and unrun. The [offline regrade](LFM2_230M.md#measured-result)
reproduced the baseline under exact published admission and preserved every
strict compression total under the EOS rule. [Output normalization](LFM2_230M.md#offline-output-normalization)
raised strict development passes from three to eight across 16 responses.
Missing-room abstention stayed at zero of four. The paired replay confirmed
Q8 and QAD matched BF16 on all eight strict compression final outcomes.
The local [single-w3 experiment](LFM2_230M.md#single-w3-projection-experiment)
verified the pinned 573,440-byte export and exact isolated Windows CPU
projection parity. The [opt-in layer-0 token path](LFM2_230M.md#opt-in-cpu-token-experiment)
now builds and passes synthetic Windows prefill, cached decode and reset.
The [230M CPU successor `c646d562`](TODO.md#lfm25-230m-task-preservation-and-ternary-follow-up)
verified 69 bindings, its reference environment and all eight study cases.
Real-model parity and quality remain gated on approval and fresh admission.
Scale recovery awaits the independent GenUni exchange. The optional frozen
output decision stays in its separate queue item.

The [350M conversion control](LFM2_230M.md#windows-conversion-result) now
admits the BF16 teacher and FP32 QAD source independently. The pinned Windows
conversion reproduced all 148 QAD tensor payloads and the whole-file digest
in the release layout. The [paired Windows CPU study](LFM2_230M.md#paired-windows-cpu-result)
is complete. Both lanes passed the same two of four cases. QAD reduced peak
Job memory from 1,367 to 509 MiB and raised mean target NLL by 0.09686.
The offline scorer rejects duplicate fields and noninteger token IDs.

The [context delivery replay](HISTORY.md#2026-12-01---startup-and-publication-context-replay)
passed at published `9b0cfe17`. The scripted startup and publication packets
replayed identically. Omitting lines 288–301 failed coverage with the byte
budget green. Repeating them failed the zero-repeat budget by 794 source bytes.

The separate LFM3 single-w3 packed checkpoint passed Windows CPU parity.
The independent bundle export passed byte readback and the focused Windows
build. At `350933ea` its CPU run inputs were reverified offline. The
[LFM3 queue](../lfm3-audio/TODO.md#lfm3-single-w3-follow-ups) owns the
remaining CUDA parity check. The unchanged GGUF package
also passed native Windows admission with all 286 tensors accounted for,
and the GGUF CPU trace command is bound to that package. The independent
raw-bundle CPU run passed at 7 GiB under the verified GenAce worker exception.
The unchanged GGUF matched the raw run exactly at the same cap and with its
own verified worker admission. The GGUF CUDA build passed. Both approved
4090 runs failed during CUDA allocation near the 7 GiB Job cap and released.
The [warmed control](../lfm3-audio/STATUS.md) reproduced that limit with all
three loaded CUDA libraries bound. The 8 GiB synthetic control held all 286
warmed allocations together and released. Numerical parity and model memory
measurement remain in the [LFM3 queue](../lfm3-audio/TODO.md#lfm3-single-w3-follow-ups).
The [checkout runner](../lfm3-audio/TERNARY.md#verify-an-owned-packed-cuda-run-offline)
now prepares the selected plan offline and has model-free lifecycle proof.
The [LFM3 scale-derivative contract](../lfm3-audio/TERNARY.md#export-and-verify-a-gguf-scale-derivative)
passed synthetic CPU admission and packed projection tests against its parent
binding. Real-model derivative parity remains separate from that result.
The follow-up recheck repaired derivative JSON admission. The local CUDA
preparer and offline verifier both check the exact retained GGUF CPU
command. The offline verifier also requires the sealed CUDA arguments to
match the Job command.
The Candle-side [scale exchange](../lfm3-audio/TERNARY.md#check-a-recovery-checkpoint-exchange)
passed paired synthetic export, fixture intake, and native replay. The
checkpoint test now verifies the intermediate scale and projection before
comparing the unchanged derivative bytes. GenUni producer evidence remains
pending.

Published Candle `b6ebaad7` includes the four [packed CPU formats](../fork-compat/BONSAI_CPU.md),
original Qwen3 packed text fixtures and the Bonsai hybrid CPU transform
tests. The local pinned 2B PTQ1_0 follow-up passed
[Windows CPU parity](../fork-compat/BONSAI_CPU.md#bonsai-2-2b-ptq1_0-windows-cpu-qualification)
and [RTX 4090 parity and packed residency](../qwen35/STATUS.md#bonsai-2-2b-ptq1_0-cuda)
on the [exact scoped delivery candidate](D:/Compact_Evidence/candle/runs/bonsai2-supplier-candidate-20261129/summary.json).
The same Windows release executable passed both model replays and the
CUDA device-admission regression. The
[Bonsai queue](TODO.md#bonsai-packed-text-follow-ups) holds consumer
qualification. The 27B proof covers header admission.

The accepted November 10 [LFM2-MoE implementation](../lfm2-moe/STATUS.md) is the
active capability batch. It is independent from completed D1 and earlier audio
maintenance. Its own [TODO](../lfm2-moe/TODO.md) owns native/GGUF, CPU/CUDA and
opt-in Edge acceptance. Candle source progress was published at `95df99a0`.
Packet `00ab6c5e` consumed its attempt and stopped at the first CPU comparison.
After the comparator repair, retained logs show sampled logits already differ
at prefill and top-1 differs at zero-based position 2. The paired CPU trace
found exact embeddings, first drift at layer-0 RMSNorm and five Q8_K half-tie
byte differences on common normalized inputs. Offline replay isolated their
layer-0 effects. The isolated CPU diagnostic validated both controls and all
three arithmetic variants in two bounded attempts. Only the RMSNorm-only
variant restored position 2. With both switches the first projection nearly
matched while later sampled prefill drift grew. The complete layer-0 CPU pair
measured its largest increase at the dense FFN down projection. The matched
replay attributed that increase to incoming SwiGLU drift crossing a Q8_K
rounding threshold. The SwiGLU replay isolated the retained up operand as the
factor that changes the rounded byte. The matched FFN up replay measured
both dot-kernel and input-scale effects. Matched-residual FFN RMSNorm tied
the seven row-16 scale changes to the ShortConv mixer output. The matched
output replay reproduced both mixer tensors and isolated the peak row-16
difference to the projection input. Dot differences also affected downstream
scales. The crossed replay measured a larger channel-557 shift from the
convolution on either C background. The shared-input convolution replay
reproduced both controls and traced the larger row-16 channel-306 shift to
the incoming `B × X` product. The completed input-projection replay matched
all Q8_K operands and attributed that product drift to the dot kernels.
The completed dot trace reproduced the six B/X values and localized the
first differences to the F32 schedules in block 0. The arithmetic replay
matched the reference witnesses with combined integer scale/min folding and
separate F32 accumulation. The isolated candidate now matches all 36 GEMM
rows and the final GEMV row bit for bit. The full mixer replay matched
`B × X` and found the first remaining difference in convolution. The tap
replay reproduced both F32 accumulation orders and the row-16 gate. The
isolated output projection matched all 37 rows on the reference gate. The
composed replay matched all 37 rows through FFN RMSNorm and recovered all
seven row-16 Q8_K scales. The FFN up trace localized the remaining witness
differences to F32 accumulation. The full FFN up projection matched all
435,712 reference values with the corrected schedule. The SwiGLU replay
recovered the original down-projection rounding witness. Reference SiLU
recovered all 470 remaining Q8_K scales. The offline FFN down trace
matched both native values at row 16, channel `1649`, and found the first
F32 contribution difference in block 0. The isolated Q6_K replay
matched all 75,776 reference projection outputs, including the final
row, and reproduced the stock Candle control. The offline final residual
addition matched all 37 rows of the reference layer-0 output. After
fixing four Q4_K packing widths, one isolated Candle run from the
frozen IDs matched all checked layer-0 stages and the full final output.
A fresh full-model CPU prefill reproduced the verified layer-0 output
and matched llama.cpp's final-position top token `207`. The nine
sampled logits had a maximum absolute delta of `1.313808`. The review
rechecked the retained logits. Packet `8060130a` at published Candle
`72a53981` consumed its native attempt after matching the layer-0
entry and finding the first mismatch in layer-1 weighted RMSNorm.
One composed offline replay at `60ce38d4` matched all ten layer-1
checkpoints, including the full `l_out-1`. Layer-2 packet `623dc38e`
recorded its attempt and then stopped at reference admission before either
probe launched. Successor `0e236955` passed admission and ran once on CPU.
Both engines matched the entry and weighted RMSNorm bit for bit. Candle
stopped at the first query projection value. The offline replay reproduced
both outputs with matched Q8_K operands and found the first F32 difference
in block 0. The isolated schedule probe built successfully, then stopped
at replay admission. A later replay-only packet reused that executable
and matched all 37 query rows bit for bit. The key projection replay also
matched all 37 rows. The corrected Q6_K value probe matched all 37 rows
bit for bit. The weighted RMSNorm replay also matched all query and key
values before RoPE. After a quiet window opened, one offline RoPE replay
matched all query and key values bit for bit. Offline replays matched
the causal attention values and the Q4_K attention output projection on
all 37 rows, including pre-dot Q8_K and the row-36 mixer output. Adding
the layer-1 output and mixer in F32 and replaying weighted FFN RMSNorm
matched all 37 normalized rows. Offline packet `47f523cd` matched all
2,368 layer-2 F32 router logits before sigmoid, including all 64 in row 36.
Offline packets `996fe7b0` and `17d27ea3` also matched all 2,368 sigmoid
probabilities and all 2,368 expert selection scores bit for bit. Both
attempts released their Jobs. Offline packet `91a27e18` also matched
all 148 ordered expert IDs, including row 36 `[54, 37, 30, 20]`.
Packet `62ab7c06` then matched all 148 unbiased gathered weights, including
row 36. Raw-sum packet `6db2c79c` reproduced all 37 pinned GGML controls
and stopped at Candle's first difference in row 1. The
[MoE status](../lfm2-moe/STATUS.md) records exact raw sums and all 148
normalized weights verified against each engine's denominator formula.
The offline expert replay matched all layer-2 gate and up values before
weighting, all 227,328 split SwiGLU values and all 303,104 Q6_K expert down
values. The isolated sparse expert merge now matches both accumulation
controls. The maintained candidate starts with Candle causal attention on
the matched Q/K/V and positions before connected layer 2.
The first admitted Candle replay stopped at token 1, head 0, channel 0
after matching all 2,048 values at token 0. The completed paired trace
reproduced both output controls and located the first difference in the
two visible raw F32 Q·K scores. A follow-up reproduced all four score bits
and explained the difference by the native dot accumulation order. With
common scores, both engines matched scaling, probabilities and the final
attention value at the witness. Connected CPU packet `93cc154a` binds the
isolated candidate to the hash-bound layer-1 output and the 27 retained
comparison tensors. Model-free preparation and the whole-file hash passed.
The admitted connected attempt matched all nine stages through Q/K RoPE
and stopped at the first unexplained attention value at token 1, head 0,
channel 1. The packet is consumed and the Job released its process. The
channel-1 replay matched through value reduction on common scores. The
full shared-score replay then matched 2,056 outputs and stopped at token 1,
head 0, channel 8 with equal probabilities and rounded products. A
follow-up reproduced both output bits with fused and separate accumulation.
The replay-only successor closed isolated value reduction on identical
probabilities and V. Both engines matched 75,776 values against their own
orders and released their Jobs. The connected successor passed the ten
stages through attention and stopped at the mixer. The paired replay
reproduced both retained mixers in both engines on shared inputs. The
next connected attempt passed the mixer and stopped at FFN RMSNorm.
The paired offline replay reproduced both normalized tensors bit for bit
using their corresponding shared F32 residuals. The
connected attempt `e73f4816` passed that checkpoint and stopped at the
first router logit difference. Both engines reproduced both router controls
on shared inputs. Connected packet `a21893d2` passed those router
controls and stopped at the first sigmoid probability mismatch. Both
engines reproduced both probability controls on shared inputs. The
connected attempt `05899599` passed the sigmoid controls and stopped at
the first expert selection-score difference. Both engines reproduced both
score controls on shared inputs. Both engines then matched all 148 gather
weights per frozen input. Connected packet `f7a9f73f` passed through
normalized weights and stopped at expert 37's gate projection. The
full shared-input replay matched all gate outputs on both inputs in both
engines. Connected packet `f007a0a9` matched its whole-gate control and
stopped at expert 37's up projection. Both engines then matched the full
up projection on both FFN norms. Inert successor `2a47477d` binds the
verified SwiGLU and Q6_K down controls and passed inert review. Successor
`cc7662ea` retains those controls and passed local review with the exact
LFM3 test additions bound and the full GGUF SHA-256 verified. The
[MoE queue](../lfm2-moe/TODO.md) records the connected pass of rebound packet
`9c8006a5` through all 27 comparisons. Production packet `d91a095a`
stopped on the arithmetic CPU top token at position 2. The maintained
ShortConv input projection and B × X matched on all 37 rows. The connected
CPU replay stopped at ShortConv convolution. The maintained tap-order port
then matched convolution bitwise. With tiled F32 dense Q6_K down, the
source-bound replay matched all 37 rows through layer-0 `layer_out`. The
maintained layer-1 replay also passed through `layer_out`. Maintained
layer-2 packet `2aa2ed81` passed all 27 offline checks. Production packet
`88c5952f` passed CPU arithmetic and stopped at CPU Unicode position 2.
Unicode CPU packet `aa71f36b` matched through layer-2 Q/K RoPE. The maintained
MoE CPU attention kernel matched the frozen score, softmax and value controls.
Connected CPU packet `f7ef7c65` passed all 27 checks through `layer_out` on
32 Unicode rows, including the two independent routing formulas. Production
packet `18e27010` passed both CPU cases and stopped on RTX 4090 arithmetic
at position 2. The [MoE queue](../lfm2-moe/TODO.md) owns the bound paired
trace for the first CUDA arithmetic divergence.
The square ShortConv repair and CPU/RTX 4090 fixture coverage were
published at `60ce38d4`.
The production qualification inventory now binds the example
package's build script and its local inputs.
[MoE status](../lfm2-moe/STATUS.md).
The local qualification comparator requires both engines to
report the frozen continuation. The later production qualification packet
needs a reference binary from the updated probe source.
Builds, further production model execution, deployment and consumer adoption
remain held.

The separate 24B QAD-Q2 candidate header has 428 tensors and a tied output
table. Q2_K appears in 95 routed expert banks. Nineteen expert banks use
Q4_K. The 107 Q8_0 tensors include the embedding and both dense FFNs.
The [local CPU dispatch](../lfm2-moe/STATUS.md#local-24b-qad-q2_k-cpu-dispatch)
passed model-free mixed-bank projection, grouping, cached decode and reset.
The [CPU packet contract](../lfm2-moe/QUALIFICATION.md#qad-q2-windows-cpu-qualification)
now enforces selected-logit and reset agreement, packed expert storage and
owned Job evidence. Both owned Release links passed with clean Jobs. The
pinned full GGUF and archive matched their locks. Model-free inspection and
readback passed on the linked executables and the actual GGUF. The
capacity-admitted CPU attempt completed both arithmetic Jobs with exact
individual resets, then stopped on selected-logit and top-token disagreement.
Its single attempt is consumed. The follow-up trace matched embeddings and
the layer 0 normalization exactly. The first difference was the layer 0
ShortConv output, with 0.00209966 maximum and 0.00025048 RMS error.
The R15 replay located the first differing operation at the Q8_0 input
projection. Both CPU ShortConv projections now use the pinned reference's
Q8_0 activation policy in the local candidate. The repaired Mixer matched
all 75,776 output values bit for bit on the shared retained input.
The model-free prelaunch check now refuses live source drift, and the
arithmetic gate shares the final grader and its failure diagnostics.
The Windows CPU successor passed input readback and ran arithmetic once.
Both Jobs exited 0 with exact self-reset and all eight top IDs matched.
The selected-logit comparison still failed, starting at prefill
(0.26338959 maximum against 0.25). The attempt is consumed. Unicode remains
unrun. The R16 follow-up below records the diagnostic.
[CPU arithmetic terminal](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cpu-attempt-r15-20261201/summary.json).
[ShortConv replay and Windows proof](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-shortconv-r15-20261201/summary.json) ·
[QAD-Q2 CPU qualification queue](TODO.md#separate-follow-up--lfm25-24b-a2b-qad-qualification).

The approved R16 Candle-only diagnostic consumed one trace on the same
37 tokens. It reproduced the successor's selected prefill logits and
top ID exactly. Eight GenAce workers passed the fresh admission census.
The CPU Job exited 0 after 7.945 seconds with 9.11 GiB peak Job memory
and clean process release. The first of 49 aligned checkpoints to
differ was `residual-1` at `2.14763e-6` maximum absolute error and
`7.69105e-8` RMS. The preceding `ffn_norm-1` and the reconstructed
post-mixer residual input match exactly. [R16 CPU trace terminal](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-r16-20261201/terminal.json) and the
[layer 1 replay inputs](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-r16-20261201/layer1-replay-inputs.json) bind the result.

The pinned layer 1 replays reproduced both retained residuals exactly.
Gate, up, SiLU, gate/up product and shared-operand residual addition
matched bit for bit. The first divergent operation was the Q8_0
dense down projection, with 2,030 differing values and `2.14763e-6`
maximum absolute error. The local x86-64 CPU F32 dense down repair
keeps generic tiled matrix multiplication and uses the existing
GGML Q8_0 activation policy. The repaired operator matched all
75,776 down and residual values. The Windows gate passed 34 focused
tests, the locked `lfm2-moe` example check and strict Clippy.
[Layer 1 dense down replay](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer1-dense-replay-20261201/summary.json).

The R17 Windows CPU arithmetic qualification on `9c4ca309` consumed
packet `4e87a536` once. Both Jobs exited 0 and reset exactly. The
reference reproduced all retained logits and top IDs. Candle reported
7,296 packed expert matrices totaling 8,427,405,312 bytes. Across the
56 selected logits, maximum absolute error was `0.792271` against
`0.25` and RMS was `0.302012` against `0.08`. The absolute limit first
failed at prefill (`0.525183`). The first top-ID mismatch was at
zero-based position 2 (reference `5141`, Candle `6986`). The grader
exited 1 and the controller stopped before Unicode. CUDA remains held.
[R17 CPU attempt receipt](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cpu-attempt-r17-20261201/summary.json).

The R17 Candle-only diagnostic reproduced all seven prefill logits and
top ID `207` bit for bit. Its single Job exited 0 in 6.898 seconds at
9.11 GiB peak Job memory. The controller exited 0 and both owned
processes were released. Eight GenAce workers passed fresh admission.
The 50 aligned checkpoints include the restored `residual-14`.
The layer 0 and 1 residuals and `mixer_norm-2` matched exactly. The first
difference was the layer 2 attention output, `mixer_output-2`, at
`0.001160603` maximum absolute error and `7.30819e-5` RMS.
[R17 CPU trace and retained operands](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r17-prefill-trace-20261201/summary.json).

The layer 2 CPU replay reproduced both retained attention outputs
bit for bit. With identical `mixer_norm-2` rows, stock Candle first
differed in the Q/K/V Q8_0 projections. The x86 repack uses Q8_K
activations. Generic tiling alone and the explicit GGML Q8_0 path each
matched all nine reference checkpoints, including all 75,776 output
values. Both builds and all three Jobs exited cleanly.
[Layer 2 CPU replay](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r17-layer2-attention-20261201/summary.json).

The R18 mixer published at `f3855c0e` uses explicit GGML compact Q8_0
for Q/K/V/output with x86-64 CPU F32 input and packed Q8_0 weights.
The synthetic
fixture exercised VNNI Auto at 37 rows and one row and proved exact
prefill, cached decode, KV state and reset on the repaired route. The
production mixer matched all nine retained layer 2 checkpoints and all
75,776 output values bit for bit. The locked Windows example build and
strict Clippy passed. The retained operator proof uses a debug build.
The locked offline R18 Release successor (`81bcb70d`) consumed packet
`8c7fce4b` once with nine freshly verified GenAce workers. Both CPU
Jobs exited cleanly, both resets were exact, and all eight top IDs
matched. Arithmetic failed the selected-logit limits. Maximum error
was `0.835190` and RMS was `0.289932`. Prefill exceeded the absolute
limit at `0.468111`. Unicode and CUDA remain held.
[R18 CPU qualification receipt](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r18-cpu-20261201/qualification-receipt.json).

The R19 connected Release trace reproduced the seven R18 prefill
logits and top ID. Layer-2 attention, its residual sum and FFN
normalization were exact. The first difference was `residual-2`
at `[0, 0]` with maximum error `2.38419e-7` across that tensor.
The Job exited cleanly. The isolated layer-2 replay reproduced
both saved residuals exactly. All 148 selected expert IDs matched.
R20 and R21 closed the QAD-Q2 CPU discrepancies. The clean Windows
Release packet `6461ceb7` matched arithmetic, Unicode and reset exactly.
The [MoE qualification record](../lfm2-moe/STATUS.md#r22-qualification-contracts)
binds the clean CPU proof.

CUDA packet `fa4f3f94` consumed its attempt on arithmetic. Against
`d9816038`, selected logits exceeded tolerance from position 0 and the
first top-ID mismatch was at position 2. CUDA reset and VRAM release
passed. Unicode remains gated on arithmetic parity. The isolated 37-row
replay matched embeddings and mixer RMSNorm bit for bit and located the
first difference at layer-0 `shortconv.in_proj` on shared input.
The [bounded CUDA repair](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-shortconv-repair-20261202/fixtures-terminal.json) matched all retained
projection values bit for bit. The [inert CUDA packet `4d8de791`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-arithmetic-successor-20261202/packet-readback.json)
bound the repaired snapshot and verified CPU baseline. The classifier
reseal superseded that preparation. The [current packet ledger](../lfm2-moe/STATUS.md#current-qad-q2-packet-ledger)
owns the remaining trace gate and its exact intake.
[R24 build execution audit](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r24-intake-20261202/build-execution-audit-final.json).
The fresh-build provenance path now checks the exact Job, producer,
payload, Cargo working directory and selected executables. It passed a
[native fixture](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-provenance-publish-20261202/native-fixture/fixture-terminal.json)
with two tiny Cargo targets, and a repeat refused the cached output.
Later fresh captures are recorded in the owning packet ledger.
The [classifier successor `7887775c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-genace-reseal-20261203/cuda-final-readback.json)
retains the same binary, CPU comparison and resource limits. Its first
native admission verified the updated GenAce workers and refused the
active EdgeSymbio Job. After that Job cleared, fresh admission verified
eight GenAce workers and dispatched arithmetic. All eight top IDs
matched, but max and RMS logit errors were 0.598482 and 0.195943 against
limits of 0.25 and 0.08. CUDA reset was exact, the Job exited cleanly,
and VRAM returned within 36 MiB of baseline. The packet is consumed.
Unicode remains gated on arithmetic parity and fresh admission.
[Arithmetic disposition](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-genace-reseal-20261203/arithmetic-disposition.json).
The [offline localization](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-7887775c-prefill-localization-20261203/localization.json)
reconstructed identical gated convolution from shared layer-0 projection
rows. CPU compact Q8_0 and CUDA MMQ D4 output-projection activation
schedules differed in 2,366 of 2,368 scales with identical int8 codes.
The [native boundary capture](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer0-out-proj-20261203/comparison.json)
linked the CUDA candidate's retained core library and archive. Input
projection and all 75,776 gated convolution values matched bit-for-bit.
The first captured difference was `out_proj` at row 0, channel 0,
with `2.79248e-5` max error and `1.90505e-6` RMS across the 37 rows.
That capture stopped before residual and FFN. Connected final-logit
parity remains open.
The [scoped ShortConv repair](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-shortconv-out-proj-fix-20261203/comparison.json)
uses the CPU-ordered Q8_0 schedule for both ShortConv projections.
The 37-row replay matched every output projection value, preserved
input projection and the neighboring Q4_K route, and matched the
post-mixer residual and FFN norm bit-for-bit. The next difference is
the layer-0 dense Q8_0 FFN gate and up projections on that shared norm.
Their max errors are `1.06603e-4` and `5.89043e-5`, respectively. The
post-FFN residual differs by up to `6.84522e-5`.
The [dense gate/up repair](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-dense-gate-up-fix-20261203/comparison.json)
uses the CPU generic tiled rounding and ordered Q8_0 CUDA reduction for
both dense projections. Gate, up, and the resulting activation all
matched bit-for-bit across the same 37 rows. Both ShortConv projections
and the Q4_K control remained exact. The isolated down projection on
the shared activation and the post-FFN residual both differed by up to
`8.65012e-6`. Two native captures produced identical arrays and cleaned
up their Jobs. Desktop GPU clients changed during both capture windows,
so the exact postflight roster check remained refused. The separate
CUDA regression Job passed.
The [dense down repair](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-dense-down-fix-20261203/comparison.json)
uses the CPU compact Q8_0 schedule on CUDA. Down matched on both
the shared activation and the connected layer-0 activation. All
75,776 final residual values matched bit-for-bit. ShortConv, gate/up
and the Q4_K control stayed exact. The Job and GPU postflight passed.
The fresh arithmetic-only CUDA packet `547e7d5c` linked the eight
layer-0 source updates to a locked Windows release build. All three
focused CUDA regressions passed. Against retained CPU packet `d9816038`,
reset matched exactly, but the top token at position 2 differed
(CPU `5141`, CUDA `6986`). The 56 logits had maximum error `0.47995`
and RMS error `0.24019`, beyond the `0.25` and `0.08` limits. Position 0
already exceeded the maximum at `0.34599`. The Candle Job exited cleanly and sampled VRAM peaked at 11.51 GiB.
A separate GPU client appeared at postflight and the device stayed
above the release tolerance, so the strict release check failed.
Packet `547e7d5c` is consumed. Unicode remains held. The local CUDA
prefill observer passed three native model tests and two CLI-bound
tests. The [local closeout](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/observer-closeout.json)
binds the source, CUDA example check, Job exits and offline comparator controls.
[CPU trace `a060486c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/cpu-trace-terminal.json)
passed once after fresh verified-GenAce admission. All seven position-0
logits matched `d9816038` bit-for-bit on the same 37 tokens. Top ID
`207` matched. The Job produced 56 bound tensors, peaked at 9.03 GiB
and released its process. The paired CUDA trace awaits fresh approval.
[Arithmetic readback](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer0-connected-cuda-20261203/attempt-02/independent-arithmetic-readback.json).
[Historical CUDA terminal `fa4f3f94`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r23-cuda-qualification-20261202/qualification-terminal.json).
[Projection replay](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-prefill-position0-20261202/localization.json).

The [completed history](../lfm2-moe/HISTORY.md#2026-12-02---clean-24b-qad-q2-cpu-qualification)
retains the R18–R21 diagnostic receipts.

The preceding upstream-sync publication is `5f094821fa7612bdeea156f729ba6de35cda3e5d`,
including local merge `311d267b` of Candle 0.11.1 at
`cfcbd7186d13271843ce7eb41d25659bd0835850`, from clean fork `7b9b9a94`.
It imports the five official commits, preserves ug/onig/CP437 and existing
overlay behavior, and limits third-party lock version changes to ZIP 9.1.3
and its required typed-path 0.13.0. [UPSTREAM_SYNC](UPSTREAM_SYNC.md) owns the
current source/verification contract. Exact local merge identity, commands and
final gate results are retained in
`D:/Compact_Evidence/candle/runs/upstream-sync-20261103-cfcbd718/summary.json`.
Local merge `311d267b` preserves both the fork and upstream histories. It passed
the maintained native gate (609 Rust tests, 14 ignored), 197 release assertions
on each PowerShell host, 65 targeted CPU tests, strict CPU library Clippy and
all overlay/manifest checks. These are retained local-integration results.

The guarded publication delivered this upstream scope and four completion
records. Its exact delivery commit/tree, fresh clean-commit gate and confirmed
remote result belong to
`D:/Compact_Evidence/candle/runs/upstream-sync-publish-20261103-311d267b/publication.json`.
Only that receipt establishes publication. Model runs, package builds,
installation and activation remain held. Metal runtime/parity is unverified
on Windows; frozen release inputs and consumer qualification/pins are unchanged.

The November 8 owned-cleanup pass removed the exact previously inventoried
`target/debug/incremental` generation (13,400 files) and ten redundant local
audio logs. It removed 10,546,274,008 logical bytes; C: free space increased by
9,394,388,992 bytes during deletion, with concurrent activity limiting attribution.
Existing Cargo/cache locks were acquired and released, and all 77 protected
artifact hashes matched before and after. The logs remain byte-exact members of
the historical audio `software-proof.zip`; the cleanup manifest maps each removed
path to its retained member. The result and final checks belong to
`D:/Compact_Evidence/candle/runs/owned-cleanup-20261108-5f094821/summary.json`.
Unique diagnostics, compiled outputs, dependency caches, reference inputs, model
assets and retained publication/runtime proof are preserved. The cataloged
`D:/CodexStorage/build/candle-zip-parent-20261017` build exception was already
absent at inspection; that pass removed no external files. Its original STATUS
and TODO edits remain preserved within the current uncommitted capability work.

The independent native [LFM3-Audio source](../lfm3-audio/STATUS.md) and subsequent
WAV repair are published through `a213f04f1b404c5b404172c84223ca1776136ec2`.
The review/recheck kept the WAV finding closed and corrected stale
publication/consumer handoff records. That five-file documentation delivery is
recorded separately in the audio STATUS. Its own TODO/source map owns audio
acceptance. D1 remains maintenance-complete and consumer pins stay frozen.

SymbioVoice's portable receipt/catalog handoff is now verified closed. No
Candle audio implementation or catalog repair remains; the next bounded voice
coverage/source review and model-free preflight plan belong to the consumer
queues. Audio STATUS/HISTORY bind the closure without new native qualification.

D1 pixel-cap hardening is published at
`27f24e9fc9e9d46fd25549655c3a6617eea75e4a`, from baseline
`443f67c57a37178dd1bf39d7fc06eebaa1a2cc57`. The D1 component is
maintenance-complete for the current tested integration. Consumer packages and
release inputs remain frozen. The exact commit/tree, clean-commit gate and
confirmed remote result belong to
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/publication.json`.

The October 26 Closeout/Publish saved the reconciled GenEye acceptance and held
adviser handoff in Candle's STATUS/TODO/HISTORY. That review confirmed the
published D1 code and admitted verdict were unchanged. Its cleanup separated
the one-attempt finish line from later deployment/usefulness gates and preserved
unproven runtime criteria after failure. No D1 implementation was reopened.
The exact delivery commit/tree, clean-commit native gate and confirmed remote
result belong to the existing D1 run's `handoff-publication-20261026.json`.

Published `443f67c5` closed compatible root-lock security maintenance from
baseline `f1b002c3733da283c57aebddd317346f5751330b`. The exact clean
commit/tree and guarded publication result belong to
`D:/Compact_Evidence/candle/runs/root-lock-security-20261025-c24a6353/publication.json`.
The reviewed ZIP-only backport `81e1aa282922110569176464f86f54640b8daed5`
has sole parent `3fa7075e536e66b024d14cee3f6f423d81d67162`; its non-force
integration preserves the preceding main file tree. Exact source, integration,
native gate and remote confirmation are retained in
`D:/Compact_Evidence/candle/runs/geneye-zip-backport-20261024-27d9b8c1/publication.json`.
GenEye's corrected finite d1 package qualification is complete at that pin.
Edge's independently adopted ZIP baseline remains
`38d90519f8ed10ddbbe160e5482b0d0089efbaad`; its storage preparation and
installed/aggregate acceptance remain under Edge ownership.
Live upstream is `9c1fcffaf956fcfd629fdddc9fc25adefb95c052`;
released 0.2.0 tag/assets remain at `9a7c65c2ebca67e7997ae1a73b652e38d0a3781f`.

## Last green verification and proven behavior

The published clean commit `27f24e9f` passed the guarded native gate: 592 Rust
tests, 14 ignored, all eight image-cap tests and 197 release assertions on each
PowerShell host. The complete guarded helper finished in 83,009 ms. Its exact
commands, runtime and remote confirmation are in the publication receipt above.
The October 26 receipt-reconciliation pass reused that unchanged Rust/bank proof
without new native or model qualification. Current guarded publication requires
a fresh native software gate against its clean commit; model qualification stays
outside this delivery.

The October 25 D1 native gate passed on Rust 1.97.1/MSVC in 122,672 ms:
592 Rust tests passed, 14 ignored, and 197 release assertions passed on each
PowerShell host. Formatting, library/example checks, strict Clippy, model-free
controls, routing, module layout, overlay ownership and whitespace passed.
Eight focused image-cap tests pass; four behavioral checks failed before the
repair. Seven independently generated Pillow 11.3 RGB cases match, including
normal landscape/portrait output, and all five original fixture hashes remain
unchanged. The checked pure helper covers 567 dimension/cap combinations without
allocating extreme images. The bicubic kernel itself is unchanged.
Exact commands, code inputs, final record checks and source identities belong to
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/summary.json`.

The subsequent read-only Review/Recheck matched all eight candidate files to
that receipt, inspected the session caller and neighboring processor tests, and
found no new D1 defect. Native test results above are reused at unchanged source;
they were not rerun for documentation cleanup. Only STATUS, HISTORY and TODO
change in this follow-up. Its exact scope and final checks are retained beside
the original summary in `review-recheck-cleanup.json`.

The source-bound October 24 Candle publication gate at `f1b002c3` passed 585 Rust tests
(14 ignored) and 197 release assertions on each PowerShell host, with native
formatting, locked/offline checks, Clippy and documentation gates. The October
17 ZIP repair separately retains its 14 focused archive tests and archive
Clippy proof; those tests are included in its native total.
ZIP 9.0.4 retains disabled default features and decoded CP437 NPZ/PyTorch keys.
The independent local consumer built all four crates and loaded tiny NPZ/PTH
fixtures without an override. These are retained source-bound results;
this documentation cleanup does not relabel them as new runtime proof.
The earlier Edge documentation delivery remains bound to
`D:/Compact_Evidence/candle/runs/edge-handoff-closeout-20261023/summary.json`.

The local root-lock security candidate passed the unmodified native gate on
October 25 with Rust 1.97.1/MSVC: 585 Rust tests passed, 14 ignored, and 197
release assertions passed on each PowerShell host. Four-library and example
checks, strict Clippy, model-free controls, formatting, layout/routing and
overlay ownership passed. Candidate lock SHA-256 is
`b7c0c561aaf0b193909317f41cb88910c04f7257d8fea4a71fa67708c836e735`.
That retained working-tree proof preceded the successful clean-commit guarded
publication at `443f67c5`; its exact receipt remains in the security run above.

The first guarded attempt at `d72b045b` stopped before pushing when the
model-free watcher test read its empty reservation as an armed record. The
test now follows the existing production readiness handshake, retaining the
five-second arm bound and original worker limits. All 17 focused native
controls pass, including empty/partial JSON refusal. Runtime code is unchanged;
the repaired publication candidate subsequently passed its full guarded gate.

GenEye's exact clean package source `3200310fba0d0c81ed9fd5ab8acff0e78c0dffa1`
and Candle `81e1aa28` passed reviewed packet `caa0c311` once on October 25:
CPU t01/i01 and cleanup preceded CUDA t01/i01. Actual work was two loads,
four requests, twelve language forwards, two vision forwards and zero output
tokens/retries. Independent same-device replay had zero answer delta; order,
Q8Rows storage, native dispatch and release of all five owned processes passed.
The allowance is consumed and closed. The
[consumer contract](D1_LOADING.md#geneye-consumer-qualification) owns exact
receipts, the unchanged eight criteria and retained image-case limitation.
Full LTS, ordinary VLM and caller usefulness remain separately owned.

GenEye's later canonical supplemental collection closes CPU LTS at the same
`3200310f`/Candle `81e1aa28`: independent index and package verification both
report 20/20. Its `controller-20261025/supplemental-closure.json` remains under
the frozen cohort's `lts-preparation/feedback-adviser-20261025/` evidence root.
GenEye has now admitted the original inline acceptance for CPU adviser packet
`78d63154` as an exact 808-byte copy, with original chat/message provenance.
The review step is closed. The review path alone exists; the other twelve future
paths, including grant, consumption and attempt outputs, remain absent. The next
step is a separately authorized finite CPU adviser attempt. Caller usefulness,
plugin 110 deployment and ordinary dense CUDA VLM/CUDA LTS remain separately
owned. [The admission record](HISTORY.md#2026-10-26---geneye-original-review-admission-and-owned-handoff)
preserves the original verdict; no installation/activation is repeated.

Edge's local model-free checkpoint
`3512099d44f5f3406f5a7be19b4f9846ddfce3f8` retains Candle `38d90519` and
ZIP 9.0.4 in all four consumer graphs. All nine packet-bound locks rehash
unchanged. Its clean canonical gate passed 34 checks plus final completion,
including 493 Python tests (seven skips) and all 16 browser cases. CPU package,
bundle/health checks and 16 packet controls passed with empty Jobs and no
forced cleanup. These are preparation results, not installed acceptance.

The model-free repair owns Vite inside the Playwright worker, stops at the first
unexpected browser failure and retains bounded result/trace artifacts before
checkout cleanup. A full nested 16-case run and a real deliberate failure prove
that path. It preserves the existing process, memory, startup and browser limits.

## Qualification failure, cleanup and limitations

Earlier Edge packet
`2a718d73190e6c8043da24b30575929f69c6c4898834a789da8b540325818f4b`
was refused at its first actual admission on October 23: three Cargo processes
and one rustc process were observed. Memory and interactive-desktop checks passed;
the failure was competing compilation. Their repository/worker owners were not
established by that census. No allowance reservation, native dispatch, model
request, fetch, installation or aggregate attempt occurred. The approval is closed
with no resample, retry or reusable remainder.

The admission process exited; no persistent owned processes or outer/aggregate
Jobs were created. At that closeout, normal-setup and installed roots were absent,
no foreign process was stopped, and Edge released the execution quiet hold. Original packet,
admission/outcome bytes and their restoration map remain under
`D:/Compact_Evidence/edgesymbio/runs/cargo-isolation-20261018/native-3512099d-20261023/`.
The browser repair and package proof remain separately bound in
`browser-review-cleanup-20261023/summary.json` under that same run collection.

The later clean Edge checkpoint
`10e970ce50adbb64f9919c6dae1e1d69687ebd9e`, tree
`03416a27865988e4a83aaa407a95a9def9f11b58`, ran exact packet
`2df06d3eca1507e91a2101bc346666f2fa78a4750a34f3a841f1aa4b603820fe`
once. Normal setup passed, but its nested canonical GenAce v2 API build could
not write the Windows crate's `full.rmeta` under the actual C: temporary checkout
(Windows error 112; Cargo exit 101, handshake/controller exit 1). Nine Rust
audits and 27 GenAce backend conformance tests passed before that failure; API
conformance, calibration, core/installed qualification and final aggregate
acceptance were not reached. The allowance is closed with no reusable remainder.
This establishes storage exhaustion, not a GenAce semantic or quota regression.

The setup light sweep executed Nomic work: 16 proofs reported 11 real outputs,
one missing asset and four gated results. There were zero positive-token-cap
text requests; total model calls were not independently measured. No installed
attempt or push occurred. All six Jobs were empty without forced Job cleanup;
three `vctip` helpers were explicitly terminated by their producer. The owned
temporary checkout was removed, all four quiet holds were released, and no
foreign process was stopped. Original failures, cleanup and restoration records
remain under `native-10e970ce-20261023/summary.json` in the same Edge collection.

Earlier `86e1eb10` deadline, `594ad6f9` Cargo-source and `e9d1003f` browser
failures remain historical and closed. Original e9 browser traces were lost;
the retained raw log/journal and later retention repair do not recreate them.

The historical ZIP-backport audit at RustSec DB `21d909e4` retains eight
h2/rustls/root-certificate findings. The published compatible root-lock repair
closes all eight plus Tokio's existing Unix I/O-safety warning at the same
database, with zero vulnerabilities/unsoundness warnings and five unchanged
unmaintained notices. The [security contract](../fork-compat/DEPENDENCY_SECURITY.md)
owns exact patches, caller scope and passing native regression proof. The
selected Done When is complete; GenEye's locks and frozen `81e1aa28` are unchanged.
The older October 17 five-finding
audit and missing-WSL-disk observation retain their historical scope; this
review does not claim a fresh advisory database or Candle WSL replay.
Q8/Nomic defaults, disabled GPT profiles and immutable releases are preserved.
The preceding security and image-cap publications and their reviews are
complete. The October 26 handoff publication covered only three reviewed records
on Candle `origin/main`; it grants no further publication authority. GenEye's CPU adviser
attempt, package assembly, further model runs, installation, activation and
plugin changes remain held.

## Active files and exact next task

Published Qwen3.8-27B runtime `e1a3cf34` passed production text and
single-image parity on Windows CPU, then on the hybrid RTX 4090 with the
AVX-512 BF16 host encoder. The 128-token cases use the pinned Q4_K_M
backbone and BF16 projector. [Proof and scope](../qwen35/VISION.md#published-runtime-qualification).
The [Candle prompt and one-image example](../qwen35/VISION.md#prompt-and-image-file-example)
passed on CPU and hybrid RTX 4090. The [practical profile](../qwen35/VISION.md#practical-context-and-image-profile)
also passed on both backends at 512 positions and 256 image rows.

The Candle ViT embeddings API now returns an actionable error for unsupported
positional interpolation. Native regression tests confirmed the old panic and
verified both the error and the fixed-size control on the repaired source.
[ViT maintenance proof](HISTORY.md#2026-11-29---vit-positional-interpolation-error).

The active implementation is the separate [LFM2-MoE capability](../lfm2-moe/STATUS.md).
Its model modules, shared crate-private mixers, tiny fixtures, local example and
owning records are under active work. Its STATUS/TODO bind current proof and the
exact next gate. The prior owned-residue cleanup remains complete. Use cached
dependencies, `CARGO_INCREMENTAL=0`, `CARGO_BUILD_JOBS=2` and locked/offline checks.
The current Candle source publication is bound to the MoE STATUS and its guarded
receipt. Production runs, package assembly, installation, activation and final
Edge pin adoption remain held; consumer-owned planning below grants no execution.
The finite LFM3-Audio implementation
and portable catalog handoff are
closed, as recorded in [its STATUS](../lfm3-audio/STATUS.md) and
[TODO](../lfm3-audio/TODO.md). No further audio implementation is selected; the
remaining voice gap/source review and preflight planning stay consumer-owned.
The eight-path image-cap batch is already published; its implementation and
fixtures remain unchanged. Existing security pins and consumer locks are
preserved; audio adds only a direct edge to the already-pinned RustFFT dependency.
Dimensions are positive, source-bounded and checked against the requested cap;
every valid legacy size and the original resampler are preserved. Oversized
results alone shorten their longer axis. D-0074 keeps the historical invalid
`9x1`, cap-six golden separate from corrected cap-six output. A focused image-cap
route keeps the existing 256 KiB context ceiling. Proof is retained under
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/`.

The root-lock security batch remains complete, with its original source-bound
claims. No package build, consumer repin or new model qualification is selected
by this review/recheck/cleanup pass.
The image-cap item is closed; no further D1 implementation batch is selected.
Full-resolution RGB conversion and the horizontal bicubic intermediate
remain unchanged. The cap limits returned pixels, not peak temporary memory;
no allocation optimization or measured memory-regression claim is included.
The completed image-cap delivery and October 26 handoff used `.tools/gitpush.ps1`
and confirmed their exact remote commits. The audio source was also delivered
through that guarded helper at `6a46737c`; its separate
[STATUS](../lfm3-audio/STATUS.md) binds that receipt and retained qualification
limits. The seven-file parser repair was published at `a213f04f`; its receipt
does not renew model or consumer qualification. Current TODO reflects the
implemented SymbioVoice adapter, closed portable traceability and separate
consumer-owned coverage planning.
GenEye owns its receipt admission and current-state/TODO updates.
The original review, native and publication receipts remain unchanged. A live
CPU adviser attempt still needs an exact grant and fresh admission under its
existing limits.
The immediate handoff ends with one terminal attempt and its evidence. Any
failed runtime criterion remains open; later plugin/usefulness acceptance stays
separate and supplies no retry authority.
The supplemental datasets unit/doctests passed
but invoke the Hub; their network/cache activity was not measured and is not
claimed as deterministic offline proof. Preserve the published `81e1aa28` and
consumer package cohorts; a local main dependency repair does not repin consumers.

Edge owns `R-ES-CORE-RELEASE-PREP-001`: prove actual temporary/model/Cargo
placement and sufficient capacity, preserving same-volume shared-cache identity,
pins, CPU defaults and existing limits. Use bounded model-free proof, then renew
exact-source canonical/CPU/package evidence and prepare a fresh packet. A native
successor requires new exact approval; earlier allowances cannot be retried.
Preserve local owner edits and the held documentation patch; existing proof
remains bound to its original clean checkpoint. Calibration/core proofs,
installed-core/RAG/recovery, aggregate acceptance, package attestation and
release remain open. Candle's
published ZIP repair and adopted consumer graphs do not need another repin.

---
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-attempt | change=route the layer-2 admission stop and successor to MoE ownership
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-successor | change=record the inert successor in the fork status
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-cpu-trace | change=route the layer-2 query mismatch to MoE ownership
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-offline | change=route the query arithmetic result to MoE ownership
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-schedule | change=route the compiled probe and remaining replay gate to MoE ownership
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-replay | change=route verified query parity and the next key projection gate
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-key-replay | change=route verified key parity and the next value projection gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-replay | change=route the offline value probe compile stop
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-recovery | change=route verified value parity and the next normalization gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-qk-norm | change=route pre-RoPE parity and the next rotary replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-rope-closeout | change=route the pre-dispatch stop and successor
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-rope-replay | change=route rotary parity and the next attention replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attn-values | change=route attention parity and the next output projection replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attn-output | change=route completed mixer proof to MoE ownership
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-ffn-norm | change=route completed FFN RMSNorm proof to MoE ownership
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-review | change=clarify which packet needs the production reference binary
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-work | change=route the unsealed router handoff to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-admission-stop | change=route the consumed router attempt to the MoE handoff
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-successor-review | change=route the verified router object to the MoE successor
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-successor | change=route the verified inert router successor to the MoE queue
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-router-replay | change=route the completed router projection and next sigmoid replay to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-router-sigmoid | change=route the proven sigmoid and next selection-bias step to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-router-bias | change=route verified bias addition and the next top-four replay to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-router-top4 | change=route the verified top-four IDs and pending unbiased gather to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-router-gather | change=route the gather admission stop to the MoE queue
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-gather-replay | change=route the completed gather and next raw sum to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-raw-sum | change=route the raw sum mismatch and native attention proof to MoE
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-maintained-reduction | change=record scoped CPU reduction and pending exact replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-replay | change=record exact raw sums and the classified denominator
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-normalized | change=record exact engine-specific normalization and queue expert projections
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-gate-up-repack | change=record exact expert projection parity
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-swiglu | change=record layer-2 SwiGLU parity and the next gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-q6k-down | change=record layer-2 expert down parity and the next gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-weighting | change=record exact weighted outputs and the next gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-merge | change=record the sparse FFN checkpoint and maintained attention gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-candle-attention-baseline | change=record the attention probe admission stop
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-candle-attention-resume | change=record the first admitted attention mismatch
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-review | change=route the attention witness to its original layouts
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-first-term | change=record the paired trace readiness
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-closeout | change=route verified reduction evidence and the trace binding requirement
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-qk | change=record the paired trace and raw dot comparison boundary
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-qk-dot | change=record the classified dot order and downstream check
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-shared-scores | change=record the matched downstream witness and connected gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-connected-prep | change=route current status to the prepared connected packet
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-connected-admission | change=record identity success and pending connected admission
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-connected-attempt | change=record the connected attention stop and cleanup
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-channel1 | change=record the matched channel-1 shared-score witness
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-all-shared | change=record the first residual value reduction mismatch
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-reduction-channel8 | change=record the explained channel-8 difference
AI-edited: 2026-11-15 | agent=Codex/root | task=lfm2-moe-layer2-value-reduction-work | change=record the offline packet stop before replay
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-replay-only-prep | change=route the verified replay-only successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-value-replay | change=record the isolated comparison pass
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-prep | change=route the verified inert successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-ffn-norm-cross | change=route verified cross-input FFN RMSNorm to the connected handoff
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-norm-prep | change=route the verified inert connected packet to review
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-stop | change=route the consumed connected packet to the router replay
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-router-cross | change=route the completed router comparison to an inert successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-prep | change=route the sealed router successor to review
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-review | change=route the reviewed packet to its held execution gate
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-sigmoid-stop | change=route the first connected sigmoid mismatch to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-sigmoid-cross | change=route the verified sigmoid controls to connected preparation
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-sigmoid-dropin | change=link to the sealed inert sigmoid successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-bias-stop | change=route the selection-score stop to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-selection-bias-cross | change=route the verified bias controls to connected preparation
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-bias-recheck | change=route the read-only gather witness to the MoE offline replay
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-up-seal | change=route the verified inert successor to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-up-review | change=route the reviewed SwiGLU comparison to MoE
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-swiglu-cross | change=route the verified SwiGLU controls to expert down
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-down-cross | change=route both layer-2 controls to successor preparation
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-down-seal | change=route the sealed SwiGLU and down successor to review
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-down-seal-review | change=route the reviewed packet to the held connected attempt
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-review-cleanup | change=surface the exact CPU and CUDA proofs and route delivery review
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-supplier-candidate | change=record the exact clean-source proof and route guarded delivery
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=surface bundle verification and pending CPU parity
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-bundle-run-proof | change=surface the bound CPU inputs and host gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-gguf-baseline | change=surface verified conversion and pending native GGUF loading
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-package-review | change=surface the verified package repairs and pending native admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-native-gguf-admission | change=surface verified GGUF admission and pending CPU inference
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cpu-trace | change=surface the bound GGUF trace and remaining inference gates
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-host-counter-verification | change=surface verified host counter checks and pending CPU admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-admission-recheck | change=surface the verified stock preflight requirement
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-preflight-freshness | change=surface the separate packed CPU proof and held CUDA gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-verified-workers | change=surface verified raw CPU parity and pending GGUF admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-raw-parity | change=surface the completed GGUF-to-raw CPU comparison
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cuda | change=surface the passing CUDA build and remaining admission gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-reproduction | change=surface the observed CUDA cap failure and model-free runner proof
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-scale-derivative | change=link the synthetic scale admission result from the fork status
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-review-cleanup | change=surface the derivative and CUDA preparation recheck repairs
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange | change=link the synthetic exchange proof and remaining producer boundary
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange-intake | change=record fixture intake readiness at the producer boundary
AI-edited: 2026-12-01 | agent=Codex/root | task=context-delivery-replay | change=record the deterministic replay and both measured controls
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-cpu-dispatch | change=record the scoped model-free CPU result
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-dense-down-replay | change=record the exact shared-input dense down repair and scoped proof
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-r21-cpu-qualification | change=record the exact two-case Windows CPU qualification
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-r21-source-scope | change=bind local proof and the separate CPU code candidate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-components | change=record packed CUDA component proof and production gate
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qad-q2-contracts | change=record the exact CPU and CUDA qualification boundaries
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qualification-recheck | change=record the rechecked CPU and CUDA packet identities
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-cuda-work | change=record bounded qualification progress
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-successor-cuda-owner | change=close clean CPU parity and bind the CUDA admission path
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-qad-q2-guards | change=record exact CUDA and build provenance evidence
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-cuda-worker-admission | change=point current status to exact CUDA admission proof
AI-edited: 2026-12-02 | agent=Codex/root | task=r13-w3-worker-admission | change=record verified 230M admission tooling and the unrun parity gate
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-24b-cuda-arithmetic | change=record the 24B CUDA arithmetic result and separate reset and release proof
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-prefill-boundary | change=record the measured layer-0 ShortConv boundary
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-shortconv-repair | change=record scoped CUDA projection proof and the next full arithmetic gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-arithmetic-successor | change=bind repaired CUDA candidate and approval gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-shortconv-publish | change=publish the scoped CUDA repair and exact packet preparation
