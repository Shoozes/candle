# Candle Fork Active Backlog

Only incomplete work belongs here. Completed narrative and superseded source
states are in [HISTORY](HISTORY.md#2026-10-14---independent-mvp-scope-freeze).
Local-only proof and original numerical/resource contracts remain mandatory.

## Release blockers

None for the published
[`candle-overlays-mvp-0.2.0`](https://github.com/Shoozes/candle/releases/tag/candle-overlays-mvp-0.2.0)
at `9a7c65c2`. The tag, source package, four asset hashes and historical tag
were verified. Completed release proof is in
[HISTORY](HISTORY.md#2026-10-14---overlay-mvp-publication-and-review).

## Current maintenance

### Separate follow-up — LFM2.5-24B-A2B QAD qualification

1. **Find the first remaining connected CUDA arithmetic divergence.**
   [Packet `547e7d5c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer0-connected-cuda-20261203/attempt-02/independent-arithmetic-readback.json)
   passed exact reset but differed from CPU `d9816038` at forced position
   2 and exceeded both logit limits. The position-0 prefill error was
   already `0.34599` max. The retained R19 trace matched the 37 token
   IDs, probe IDs and prefill top ID, but differed from `d9816038` by
   `0.46811` max at position 0. The
   [fresh CPU trace `a060486c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/cpu-trace-terminal.json)
   matched all 37 tokens, seven position-0 logits and top ID `207`
   exactly. Its 56 tensors are the bound CPU reference. The bounded CUDA observer
   preserves logits and cache on the
   [tiny native fixture](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/fixture-terminal.json).
   After approval and fresh admission for `08d413e7`, run the bounded
   two-layer trace and require its position-0 probes to reproduce the
   retained CUDA result.
   Done when the paired trace reports the first differing tensor, or
   proves the observed layers match and names the next boundary.
   For eventual requalification, require all top IDs,
   exact reset, packed residency, clean exit, VRAM release, and logit
   errors within `0.25` max and `0.08` RMS. Unicode requires passing
   arithmetic and fresh admission. Packets `547e7d5c`, `7887775c`
   and `fa4f3f94` are consumed.
   The [sealed intake `08d413e7`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/cuda-prefill-intake.json)
   remains unused. The [R27 observation](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/trace-admission-observation-20261204T013620588969Z.json)
   passed the observation gate. The launch still needs exact approval
   and fresh admission.
   The [admission preparer](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/prepare-cuda-trace-admission.py)
   defaults to observation only. Use the exact grant and fresh census
   to prepare an expiring approval under the existing limits.
   Use the [offline readback](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/review-cuda-trace.py) after dispatch.
   It verifies the dispatched Job and log before reporting the exact
   F32 words and RMS or naming layer 2. Replay a reported VRAM pass
   against the bound samples and postflight. Keep numerical evidence
   and the failed resource verdict when only the numerical inputs verify.
   [Runbook](../lfm2-moe/QUALIFICATION.md#qad-q2-cuda-qualification).
2. Integrate the [verified R26 sequence patch](D:/Compact_Evidence/candle/runs/qad-q2-r26-dropin-20261203/r26-fresh-sequence.patch)
   after reading back the sealed trace result. The live trace still pins
   the sequence helper. Use the [verified owner archive](D:/Compact_Evidence/candle/runs/qad-q2-replay-cleanup-20261203/replay-archive.json)
   with `--owner-archive` for offline replay across the change.
   Done when both execution wrappers reject v2 before admission, the
   historical v2 and retained trace still verify offline, and v3 runs
   arithmetic before Unicode. The [R27 recheck](D:/Compact_Evidence/candle/runs/qad-q2-r27-dropin-20261203/legacy-packet-recheck.json)
   verified both retained v2 packets and refused dispatch on the staged fix.

### LFM2.5-230M task preservation and ternary follow-up

1. Qualify the [opt-in layer-0 `w3` token path](LFM2_230M.md#opt-in-cpu-token-experiment)
   using the [Windows CPU successor `c646d562`](D:/Compact_Evidence/candle/runs/lfm25-230m-w3-cpu-graph-rebind-20261203/current-classifier/plan.json).
   It retains the `a2d73c30` executable, evaluator, packed weights and cases.
   The [locked Windows CPU graph](D:/Compact_Evidence/candle/runs/lfm25-230m-w3-cpu-graph-rebind-20261203/current-classifier/source-comparison.json)
   excludes the CUDA crate that owns the changed `ffi.rs` and supports
   reuse of the retained build. All 69 admission bindings passed.
   Obtain exact run approval and fresh host admission. The
   [R27 observation](D:/Compact_Evidence/candle/runs/qad-q2-r27-dropin-20261203/230m-observation.json)
   verified the GenAce roster and both memory floors. Use stock admission
   or approve the exact live roster under the retained worker contract.
   Keep one Job at a time, a 4 GiB Job cap, a 2 GiB host reserve, and clear
   build and model censuses. First require matching prefill and cached token
   IDs, full logits within `0.002`, exact reset in each lane, and clean owner
   exits. The runner then scores the eight frozen research cases. Record
   loss, paired outcomes, packed bytes, Job peaks and token-counted throughput.
   Before accepting the results, use the pinned interpreter and
   [`check-study-evidence.py --verify-trace`](D:/Compact_Evidence/candle/runs/lfm25-230m-w3-cpu-graph-rebind-20261203/check-study-evidence.py)
   to require complete EOS-or-budget traces and recomputed top IDs.
   Keep the separate output and LFM3 case sets sealed.
2. Run one scale-only recovery after the CPU study and the
   [independent GenUni checkpoint/reload proof](../lfm3-audio/TODO.md#lfm3-single-w3-follow-ups).
   Score the reloaded export on the same evaluation inputs. Improvement,
   no improvement, and regression are all valid measured outcomes.
3. Decide the optional BF16 and QAD output profile on the eight frozen and
   unrun final cases. Bind both original-prompt runs to the CPU binary and
   artifacts, then apply the same [offline rubric and normalizer](LFM2_230M.md#offline-output-normalization).
   Record content, form, EOS, abstention, memory and latency. Close with a
   bounded profile or a measured unsuccessful control. Claims spanning all
   four task types require semantic correctness on all eight cases.
4. If resident memory becomes the next priority, evaluate distinct packed
   Q6_K lookup for the published QAD vocabulary table. Done when the packed
   rows agree with dense lookup, tied output storage is accounted for,
   unsupported layouts are refused, and measured peak memory and latency
   are recorded for the same artifact.

### LFM3 single-w3 follow-ups

The pinned single-w3 raw bundle and unchanged GGUF matched on Windows CPU.
The Candle side of the synthetic scale recovery exchange passed. The next
input is the GenUni checkpoint reload proof and its two packed outputs.
The warmed allocation control held all 286 synthetic allocations at 8 GiB.
The next Candle gate is a fresh RTX 4090 numerical parity plan with actual
model memory measurement. [LFM3 owner queue](../lfm3-audio/TODO.md#lfm3-single-w3-follow-ups).

### Bonsai packed text follow-ups

The pinned Bonsai 2 2B PTQ1_0 passed local Windows CPU and RTX 4090
qualification for the fixed 32-position text profile. The proof and its
limits live in the [CPU format record](../fork-compat/BONSAI_CPU.md)
and [CUDA status](../qwen35/STATUS.md#bonsai-2-2b-ptq1_0-cuda).

The next Bonsai gate belongs to the first consumer that selects this
supplier scope. Done when the consumer pins the exact Candle commit and
replays its locked Windows CPU and CUDA text paths with the pinned checkpoint
and 32-position profile. Broader context, 27B and vision have separate
qualification lanes.

### Qwen3.8-27B first maintained Windows profile

Scope covers the pinned Q4_K_M GGUF and BF16 projector on native Windows
CPU and the hybrid RTX 4090 with an AVX-512 BF16 host encoder. The published
128-token production parity is [complete](../qwen35/VISION.md#published-runtime-qualification).

The [prompt and one-image example](../qwen35/VISION.md#prompt-and-image-file-example)
passed on both backends. [Completed work](../qwen35/HISTORY.md#2026-11-29-qwen38-prompt-and-single-image-entry-point).

The [practical profile](../qwen35/VISION.md#practical-context-and-image-profile)
is qualified for 512 positions and 256 image rows on this Windows CPU and RTX
4090. [Completed work](../qwen35/HISTORY.md#2026-11-29-qwen38-practical-context-and-image-profile).

Multi-image, image append, CUDA-resident projection, broader host support and
additional checkpoints or formats follow separate scope decisions.

### Separate batch — Qwen4 runtime follow-ups

The [Qwen4 queue](../qwen4/TODO.md) owns the pending CUDA and Metal gates.
The expert-103 control and fixed Windows CPU holdouts are complete at
their [sealed scope](../qwen4/CPU_ADMISSION.md#expert-103-sealed-cpu-quality).

The selected implementation is [LFM2-MoE](../lfm2-moe/TODO.md): native and GGUF
support, CPU/CUDA fixture proof and an opt-in Edge adapter. Its independent queue
owns the complete accepted plan and held production/publication steps.
The first packet consumed its attempt. The paired trace found the first CPU
drift at layer-0 RMSNorm and five Q8_K half-tie byte differences on common real
inputs. The CPU diagnostic validated the controls and three variants. The
combined variant brought the first projection close to the reference, while
sampled prefill drift increased and position 2 still differed. The paired
layer-0 trace localized the largest early increase to the dense FFN down
projection. The replay isolated incoming SwiGLU drift crossing a rounding
threshold. The SwiGLU replay isolated the FFN up operand, and the matched
up replay measured both dot-kernel and input-scale effects. The FFN RMSNorm
replay isolated the latter to the incoming ShortConv residual. The matched
output replay reproduced the mixer outputs and attributed the peak row-16 gap
to the input. The crossed replay measured a larger effect from the convolution.
The shared-input convolution replay attributed the larger channel-306 shift
to incoming `B × X`. The input-projection replay isolated the dot kernels
on identical Q8_K operands. The matched-dot trace located the first F32
differences in block 0. The isolated candidate recovered the reference
witnesses and matched all 37 projection rows, including the final GEMV row.
The mixer replay matched `B × X` and found the first remaining difference
in convolution. The tap replay reproduced both F32 accumulation orders
and the row-16 gate. The isolated output projection matched every value
on the reference gate. The composed replay matched through layer-0 FFN
normalization and recovered all seven row-16 Q8_K scales. The matched-input
FFN up replay matched the full reference projection. The corrected-input
SwiGLU replay recovered the rounding witness. Reference SiLU recovered
all remaining Q8_K scales. The offline FFN down trace matched both native
witness values and isolated the first difference to block 0's F32
contribution. The isolated replay matched the full reference projection.
The offline F32 residual addition matched all 37 rows of the reference
layer-0 output. The isolated Candle replay matched every checked
layer-0 stage from the frozen IDs. The full-model CPU prefill matched
the final-position top token with measured logit drift. Layer-1 packet
`8060130a` consumed its native attempt at the weighted RMSNorm mismatch.
One composed offline replay matched every layer-1 checkpoint through
`l_out-1`. Layer-2 CPU packet `623dc38e` is consumed with zero dispatches.
Successor `0e236955` consumed its CPU attempt at the first query projection
mismatch after exact entry and RMSNorm. An offline replay isolated the
query difference to F32 accumulation. The isolated GEMM/GEMV replays matched
all 37 query and key rows bit for bit. The offline attention output
projection matched pre-dot Q8_K and all mixer values. The post-mixer
residual and weighted FFN RMSNorm replay matched all normalized values.
The [MoE queue](../lfm2-moe/TODO.md) records the exact expert projections
and the verified sparse merge. The paired replay explained both raw F32
Q·K score differences at token 1, head 0. The downstream replay matched
the channel-0 attention witness with common scores. The connected CPU
attempt passed through Q/K RoPE and stopped at token 1, head 0, channel 1.
That value matches with shared scores. The full downstream replay stopped
at channel 8, where fused and separate accumulation reproduce both output
bits. The full reduction passed with identical probabilities and frozen V.
The paired mixer replay reproduced the token-1 difference by changing
the shared attention input. The paired FFN RMSNorm replay matched all
37 rows on each shared residual in both engines. The
connected attempt `e73f4816` passed the bound RMSNorm comparison and
stopped at the first differing router logit. A shared-input replay
reproduced both router controls in both engines. The
connected packet `a21893d2` passed the router controls and stopped at
the first sigmoid probability mismatch. The paired replay reproduced
both controls. Connected attempt `05899599` passed the sigmoid stage and
stopped at the first expert selection-score difference. The paired bias
replay reproduced both controls. The offline gather matched both controls.
Connected packet `f7a9f73f` passed through normalized weights and stopped
at expert 37's gate projection. Both engines reproduced all 35 groups on
both inputs. Connected packet `f007a0a9` passed the gate and stopped at
expert 37's up projection. The offline up replay matched both full controls.
The connected and maintained layer-2 investigations are complete.
[MoE HISTORY](../lfm2-moe/HISTORY.md) holds the completed diagnostics. The
[MoE queue](../lfm2-moe/TODO.md#remaining-gates-in-order) owns the retained
CPU Unicode failure from consumed production packet `88c5952f`. Production
replays, package builds and consumer adoption require separate authorization.

The latest upstream sync is published at `9b5d9166`, including merge
`cf8e9fe6` from Hugging Face Candle `9c1fcffa`.
[Integration](UPSTREAM_SYNC.md#current-integration--2026-11-29) and the
[confirmed publication receipt](D:/Compact_Evidence/candle/runs/upstream-sync-publish-20261129-9b5d9166/native-checkout/closeout-publication.json)
record the delivery. No further upstream implementation or publication
batch is selected. STATUS retains the earlier owned-cleanup receipt.
Metal runtime remains unverified on Windows. Model runs, package
builds, installation, activation and consumer adoption remain separately held.

The separately selected [LFM3-Audio implementation](../lfm3-audio/TODO.md)
owns native audio scope. The completed D1 milestone stays closed;
no additional D1 implementation batch is selected. The D1 batch is published
at `27f24e9f`; [STATUS](STATUS.md#active-files-and-exact-next-task) owns the
source-bound delivery and the completed October 26 handoff publication.
Edge's unfinished qualification remains consumer-owned and does not select
another Candle batch. Audio/WAV source is published through `a213f04f` and the
WAV finding remains closed. The adapter proposal is superseded by existing
SymbioVoice source; its portable summary/source/artifact bindings are now
verified for the recorded Windows CPU scope, and catalog registration/lock
ownership are now closed. No Candle audio implementation or catalog task
remains. The separate audio TODO identifies the consumer-owned read-only voice
gap/source-matrix review and model-free preflight plan. Live consumer status
stays in its own queue. Preserve its Candle `6a46737c` pin. The documentation
deliveries select no new Candle implementation, model/package/deployment
operation or consumer adoption.

### [ ] Portable ZIP repair: remaining Edge consumer qualification

- What: Finish Edge's installed/core qualification using the published Candle
  `38d90519f8ed10ddbbe160e5482b0d0089efbaad` and patched ZIP 9.0.4.
- Why: Candle archive/API proof and consumer adoption do not prove the installed
  Q8/Nomic, RAG and recovery paths or final package attestation.
- When: Candle repair/publication and Edge's four consumer lock adoptions are
  complete. The `3512099d` packet `2a718d73` closed on admission; the later
  `10e970ce` packet `2df06d3e` closed after storage failure. Another attempt
  requires verified source/package, a fresh packet and exact approval.
- Where: Edge owns its canonical/installed/aggregate gates; Candle compatibility
  owns the [ZIP contract](../fork-compat/ZIP_COMPATIBILITY.md) and this handoff.
- How: Edge's `R-ES-CORE-RELEASE-PREP-001` proves actual clean-setup temporary,
  model and Cargo placement plus sufficient capacity through bounded model-free
  fixtures. Preserve same-volume shared-cache identity/ownership, existing
  limits, source-bound receipts, all nine locks, Q8/Nomic defaults, disabled GPT
  profiles and immutable release identities. Renew exact-source canonical,
  CPU/package and packet evidence; do not retry a closed allowance or discard
  local owner edits and the held documentation patch to claim a clean candidate.
- Done when: Existing Candle archive/model-loading, malformed-input, Clippy and
  native proof remains bound to its published source; Edge's four consumer
  graphs and audits pass, then its fresh package/native/installed and aggregate
  acceptance pass with cleanup. Local path proof alone cannot close this item.
- Verification: Nine lock hashes match the closed packet; all four Candle graphs
  retain `38d90519`/ZIP 9.0.4. Local checkpoint `3512099d` passed clean canonical
  verification (493 Python tests/seven skips, browser 16/16), CPU package and
  16 packet controls. The browser owner/fail-fast/trace-retention repair passed
  full nested and real failure/cleanup proof under unchanged limits. Native
  admission then refused three Cargo processes and one rustc process; memory
  and desktop checks passed. No native, calibration, core sweep, installed or
  aggregate qualification ran for that candidate. Later checkpoint `10e970ce`
  ran packet `2df06d3e` once: setup and nine Rust audits passed, followed by 27
  GenAce backend conformance tests; API compilation then failed writing Windows
  `full.rmeta` on C: (error 112; Cargo 101, handshake/controller 1). Its light
  sweep ran Nomic work (11 real outputs, one missing asset, four gated); zero
  positive-token-cap text requests, total model calls unmeasured. Calibration,
  core/installed proof and final aggregate acceptance remain unrun.
- Cleanup: The `3512099d` admission process exited; zero reservations/dispatches, no persistent
  children or outer/aggregate Jobs, normal/installed roots absent, no foreign
  process stops. The execution quiet hold was released; closed approval cannot
  be resampled or reused. The later attempt also closed: all six Jobs empty,
  three `vctip` helpers producer-terminated, owned temporary checkout removed,
  all four quiet holds released and zero foreign process stops. Neither
  allowance has reusable work.
- Adoption boundary: ZIP publication and consumer pin/lock adoption are closed.
  Intervening GPT-OSS changes retain their separate experimental acceptance;
  the Q8/Nomic qualification does not activate or qualify GPT-OSS.
- Evidence: Immutable Candle `D:/Compact_Evidence/candle/runs/zip-parent-20261017/publication.json`;
  published docs `edge86-docs-closeout-20261022/summary.json` in that Candle run
  collection. Edge `D:/Compact_Evidence/edgesymbio/runs/cargo-isolation-20261018/`
  retains `browser-review-cleanup-20261023/summary.json`,
  `native-3512099d-20261023/summary.json` and
  `native-10e970ce-20261023/summary.json`. This Candle documentation publication
  is bound by `edge-handoff-closeout-20261023/summary.json` in the Candle run
  collection after guarded helper success. Earlier failed allowances stay closed;
  the original e9 browser traces remain unavailable.

## Deferred outside the MVP release

These tasks retain their acceptance criteria and closed allowances. Their
historical sequencing does not gate the source MVP; later execution needs
separate selection. Edge owns Windows core-runtime 0.2.1 qualification using
Candle `38d90519`; Symbio owns manager 0.1.1 on Codex 0.154.0. Neither requires
GPT activation or automatic adoption of later Candle revisions. Broader
GenAce/VL, new engines/providers, fast precision, voice/image promotion, broad
portability, signing and LTS remain separate.

### [ ] Maintained GPT-OSS support through EdgeSymbio and symbio-code

- What: Finish explicit GGUF/packed local loading, measured CPU/CUDA
  optimization and qualified selectable GPT-OSS-20B consumer integration.
- Why: Existing short experimental receipts do not establish a maintained
  loader, 32k capacity, performance improvement or coding-provider readiness.
- When: Deferred outside MVP; baseline and repair allowances are closed.
  Each production comparison needs fresh source/binary binding and allowance.
- Where: GPT-OSS overlay; [current STATUS](../gpt-oss/STATUS.md) and
  [LOADING contract](../gpt-oss/LOADING.md). Edge/Symbio own their integrations.
- How: Local loading/config/session fixture gate first, then profile before
  optimization, CPU before CUDA, staged 8k/16k/32k qualification, strict F32
  default and independently proven BF16. Preserve Q8 defaults and GenEye pin.
- Done when: Each advertised artifact/device/mode/route has observed parity,
  bounded memory, context/output and recovery proof, measured improvement,
  and actual Responses/tool/coding integration after authorized publication.
- Verification: Native focused/all gates and source-bound retained proof.
  Target: 32 GiB host, 20e9 GPU bytes, 30,720 history/prompt + 2,048 generated
  tokens including reasoning. Responses remains90s; WorkerRuntime remains600s;
  one route's capacity never qualifies the other. No current BF16/32k claim.

### [ ] Qualify a real LFM2.5-2.6B text adapter and Edge switch

- What: Admit an immutable trained text adapter for the accepted
  `LFM2.5-2.6B-Q8_0.gguf` base, then prove serving behavior and quality.
- Why: Candle's local synthetic LoRA mechanics do not establish competence,
  training provenance, or safe Edge session switching.
- When: After the focused Candle native adapter gate is green and GenUni has
  produced a real retained adapter artifact; before enabling product routes.
- Where: GenUni owns training, data/seed/config, held-out evaluation, and the
  target manifest. Edge owns serialized adapter size/SHA-256 verification,
  parsing, model lease, atomic switch, receipt, rollback, and API selection.
  Candle owns only the quantized LFM2 hook and admission logic.
- How: Bind the manifest to base SHA-256
  `1e22128dfa128bdfb684da167e74e072d0a056baa7d06d9f280291e2839b0fc9`
  and the exact tokenizer/conversion lineage. Provide canonical target names,
  `[rank,input]` and `[output,rank]` F32 tensors, alpha, immutable adapter
  filename/size/SHA-256, and training/evaluation provenance. Use one retained
  file handle for hash/parse, load the base with
  `from_gguf_with_base_sha256`, switch with `replace_lora_adapter`, and record
  `active_lora_identity` in Edge receipts. Reject mismatch without fallback.
- Done when: Same-base base/adapter/base sessions, cache reset, bounded
  repeated-session memory, cancellation/recovery, held-out quality, and
  unsupported paths have passing receipts on the selected native backend.
- Verification: Exact-byte artifact hashes, model-generated target inventory,
  focused Candle admission tests, Edge job/API replay, and independent held-out
  comparison. No CUDA LoRA or 2.6B quality claim follows from synthetic tests.
- Retained serving predecessor: Edge must admit the same base as a regular file
  with the required GGUF filename and make repeated retirement/cleanup-copy
  idempotent. Then collect bound responses for all eight exposed public views
  and review explanations/citations; these are not unseen-competence proof.
  Preserve the frozen 384/2048 views, sampler and no-retry policy, all slots in
  the denominator and the consumed first allowance. GenUni's distinct 3B pilot
  is not the exact-base 2.6B handoff. The complete retained prerequisite and
  partial-result contract is the
  [prior TODO](https://github.com/Shoozes/candle/blob/63f0d2cd275e4653b268939b429cbb9af25aba1a/docs/lfm2-vl/TODO.md#qualify-a-real-lfm25-26b-text-adapter-and-edge-switch).

### [ ] Close the native 3B and official 400M Q8 MMProj production proof gap

- What: Acquire and verify the immutable `LiquidAI/LFM2.5-VL-3B` native
  snapshot and the official `LiquidAI/LFM2.5-VL-3B-GGUF` text/F16/Q8_0 MMProj
  artifacts, then produce the bounded native and hybrid evidence receipts.
- Why: Candle now has the config-driven architecture, direct-GGUF Q8
  execution, hash-bound artifact admission, and fixture regressions, but
  architecture support is not production compatibility evidence.
- When: The next owner-authorized production proof lane, after the locked
  external artifacts and compatible pinned oracle environment are available;
  CPU-F32 is first and CUDA is out of scope.
- Where: `tools/lfm2_vl/reference-lock.json`, the reference manifest/inspect/
  acquire/trace/comparator tools, `candle-examples/examples/lfm2-vl/`, and the
  external snapshot, artifact manifests, traces, and receipts. Never place
  weights, caches, model code, or generated evidence in this repository.
- How:
  - [x] Lock the native 3B files, official GGUF text/F16/Q8_0 files, sizes,
    hashes, memory bounds, tokenizer markers, processor limits, and config
    dimensions.
  - [x] Admit model-provided Python only for an exact locked snapshot after
    every code file is listed and rehashed; reject moving-branch, cache-only,
    and unlisted code. The current pinned snapshot has no such files.
  - [x] Validate actual 3B config values without loading weights and preserve
    the existing native trace schema.
  - [x] Publish a separate direct-GGUF `hybrid-trace` bundle with projected
    image embeddings, prefill/decode logits, input identities, execution mode,
    Q8 tensor count, generated IDs, and cache-reset evidence.
  - [ ] Acquire the external artifacts through the guarded owner path, create
    hash-only manifests, and revalidate every consumed file after inference.
  - [ ] Run the 3B native CPU-F32 oracle/Candle comparison through processor,
    prompt expansion, all 27 vision layers, post-layernorm, projector, merge,
    prefill, cached decode, generated IDs, cache reset, and cleanup.
  - [ ] Run identical-input dense/dequantized versus native-Q8 direct-GGUF
    comparisons and prove the resolved path retains Q8 tensors rather than
    silently dequantizing.
- Done when: Both external artifact manifests match the lock; all required
  component tensors, logits, generated IDs, input hashes, cache-reset replay,
  and cleanup checks pass at their documented tolerances; the hybrid receipt
  reports `dense-dequantized` versus `q8_0-native` with a positive retained Q8
  tensor count; no production claim remains without its receipt; and the
  native/Q8 rows in `STATUS.md` and `PARITY.md` are updated from Gated only
  after that evidence exists.
- Verification: `python -m pytest -q tools/lfm2_vl/reference`, focused
  `candle-transformers`, `candle-vlm`, and `lfm2-vl` example tests, locked
  native Windows/MSVC checks, WSL `scripts/lfm2-vl/verify-baseline.sh`,
  summary-bank/mod-manifest/overlay verifiers, `cargo fmt --all -- --check`,
  `git diff --check`, and the bounded external oracle/Candle receipt audit.


### GenEye-owned release follow-up

The finite corrected-package item is complete; its retained result belongs in
[HISTORY](HISTORY.md#2026-10-25---geneye-zip-only-backport-and-finite-package-qualification)
and [the consumer contract](D1_LOADING.md#geneye-consumer-qualification).

- What: GenEye runs and accounts for one finite CPU adviser attempt after
  separate exact-packet authorization. Plugin 110 deployment and the twenty-case
  usefulness comparison remain independently owned and selected.
- Why: The controller, original independent review and corrected CPU LTS are
  complete. The remaining adviser criteria are actual runtime/replay/cleanup and
  usefulness; no additional implementation cycle is selected by this handoff.
- When: The CPU attempt remains held until an explicit grant and fresh quiet/
  resource admission. Package builds, installation, activation, plugin changes
  and push remain held; earlier consumed allowances stay closed.
- Where: GenEye's active `docs/TODO.md`, `docs/releases/LTS_CURRENT.md` and exact
  source `3200310f` records under
  `D:/Compact_Evidence/GenEye/runs/d1-corrected-packages-3200310f-20261025-cfbcd3fc/`.
- How: Preserve `3200310f`/Candle `81e1aa28`, sealed packages, model/DLL inputs,
  completed canonical CPU LTS 20/20 and original limits. The exact original
  808-byte acceptance for packet `78d63154` is admitted with chat provenance;
  do not issue another review. Keep one CPU load/request, three language
  forwards and zero images/vision/generated tokens/warmups/retries. Preserve the
  packet's existing resource/deadline caps, stop on failure and prove release.
- Done when: The separately granted attempt completes or fails terminally with
  counters, replay, unchanged inputs and owned cleanup retained. A valid
  `needs_review` result is acceptable; no particular recommendation is forced.
  Failure closes that allowance and preserves any unproven runtime criterion;
  it does not qualify the adviser or authorize another attempt.
- Verification: GenEye owns exact packet/grant/admission associations and the
  bounded runtime receipt. [The admitted original review](HISTORY.md#2026-10-26---geneye-original-review-admission-and-owned-handoff)
  closes review only and supplies no execution authority.
- Separate remaining gates: The later frozen twenty-case usefulness comparison
  yields an explicit keep/revise/park decision. Plugin 110 deployment requires
  supported deployment, deployed-byte checks, guarded executable synchronization
  and fresh-host confirmation. Ordinary dense CUDA VLM/CUDA LTS retain their own
  consumer criteria. None is added to this one-attempt finish line or reopens
  completed CPU LTS or four-request d1 qualification.


### Conditional maintained-model qualification — Qwen recovery/projections

- What: Qualify the repaired Qwen recovery and optional Grouped projections
  against the retained exact 4B artifact and its existing pinned reference.
- Why: Authored bit-exact components and paired transfer timings do not prove
  retained-model behavior or full-model latency at the new source identity.
- When: After separately selecting a clean source/binary-bound packet and
  approving its exact finite model-work allowance. The completed d1 t01
  allowance is closed and cannot be reused.
- Where: The Qwen CPU/hybrid models, existing bounded parity/performance
  helpers and independently owned `docs/qwen35/` proof records.
- How: Freeze inputs, modes, work counts and resource limits before approval;
  preserve Sequential default, run CPU first, stop on failure and prove release.
- Done when: The selected existing Qwen reference/recovery criteria pass;
  matched Sequential/Grouped results preserve arithmetic and observer order;
  any latency claim has matched measurements, without a new speed threshold.
- Verification: Exact source/binary/artifact hashes, native bounded receipts
  and the accepted Qwen bounds/contracts in `docs/qwen35/STATUS.md` and
  `PERFORMANCE.md`. No Edge/provider activation or consumer repinning.

### Conditional upstream maintenance — disabled-feature panic fallbacks

- What: sixteen unrelated upstream model modules still use `unimplemented!()`
  when flash attention is requested from a build without that feature.
- Why: those paths can convert an unsupported caller policy into a panic, but
  they do not belong to the LFM2-VL or SnapFlash overlay and project policy
  prohibits opportunistic edits to unrelated architectures.
- When: only if the owner selects a separate upstream-wide safety campaign.
- Where: the current inventory is produced by `rg -l -F 'unimplemented!("compile
  with' --glob '*.rs' candle-transformers/src/models`; it spans Gemma, Granite,
  Llama/Mistral/Mixtral, Mimi, MMDiT, Phi3, StableLM, Voxtral, and Wuerstchen.
- How: take one model family per reviewable slice, return a typed Candle error
  from the disabled-feature helper, add a no-feature regression, and preserve
  the enabled kernel path unchanged.
- Done when: the inventory command returns no disabled-feature panic fallback
  and every affected family plus the locked/offline workspace gate passes.
- Verification: Run one no-feature regression per changed family, its focused
  crate tests, warnings-denied Clippy, the selected workspace suite, and the
  exact inventory command above.

### Conditional upstream maintenance — reachable model/operator stub branches

- What: Replace externally reachable `todo!()` branches with the pinned
  implementation when a supported contract exists, or reject the unsupported
  option/model shape with a typed error before dispatch.
- Why: Valid Rust call paths can currently panic when SNAC relative positions
  are configured, SAM relative-position tables need resizing, DeBERTa
  `z_steps > 1`, or ONNX `Gather` receives higher-rank indices.
- When: After combined-overlay 0.2.0 publication; take exactly one subsystem
  per change and obtain reference fixtures before implementing numerical math.
- Where: `candle-transformers/src/models/snac.rs`,
  `segment_anything/image_encoder.rs`, `debertav2.rs`, and
  `candle-onnx/src/eval.rs`.
- How: Add a failing edge-case regression first, distinguish advertised
  support from an unsupported configuration, use checked shapes/indexes, and
  preserve existing supported paths. Do not create one generic model adapter.
- Done when: The selected branch cannot panic on caller/model input, its
  supported result matches a pinned reference or its rejection is actionable,
  and no unrelated stub is claimed complete.
- Verification: Focused crate tests and fixture, warnings-denied Clippy,
  formatting, selected locked/offline workspace tests, and a refreshed exact
  stub inventory for the selected source file.

### Conditional core maintenance — fallible safetensors serialization

- What: Remove the device-to-host `convert_back(...).unwrap()` calls used by
  the `safetensors::View` adapters and provide a fallible serialization path.
- Why: A device transfer/allocation failure during public tensor saving can
  currently panic inside an API that otherwise returns `Result`.
- When: After combined-overlay 0.2.0 publication as an isolated Candle-core API
  safety change; decide compatibility before changing public signatures.
- Where: `candle-core/src/safetensors.rs` and its serialization tests.
- How: Materialize validated owned byte views through a fallible preparation
  step, then pass only infallible views to `safetensors`; keep CPU zero-copy or
  copy behavior explicit and avoid a new dependency.
- Done when: Synthetic device-copy/allocation failure is propagated as a
  Candle error, CPU and supported device round trips remain byte-compatible,
  and neither `View::data` implementation unwraps fallible work.
- Verification: Focused safetensors round-trip/error tests, core tests, strict
  Clippy, formatting, and the selected locked/offline workspace gate.

### Conditional core maintenance — unsupported dtype and dummy-backend panics

- What: Replace reachable integer-unary and feature-disabled dummy-backend
  `todo!`/`unimplemented!` dispatches with typed unsupported-operation errors,
  or make impossible backend storage states unconstructible outside the crate.
- Why: Public tensor unary operations can dispatch macro-generated floating
  math over integer storage, and public dummy CUDA/Metal storage values expose
  trait methods whose infallible `dtype`/`device` contracts currently panic.
- When: After combined-overlay 0.2.0 publication as one Candle-core API design
  slice; decide compatibility and trait invariants before implementation.
- Where: `candle-core/src/op.rs`, `candle-core/src/cpu_backend/mod.rs`,
  `candle-core/src/dummy_cuda_backend.rs`, and
  `candle-core/src/dummy_metal_backend.rs`.
- How: Add caller-level regressions first, reject unsupported dtype/op pairs
  before invoking scalar callbacks, and prefer preventing dummy storage
  construction over fabricating dtype/device values. Preserve supported
  integer operations and feature-enabled backends.
- Done when: Unsupported integer unary calls and disabled accelerator paths
  cannot panic from public API use, errors identify the dtype/operation or
  missing feature, and enabled CPU/CUDA/Metal behavior is unchanged.
- Verification: Focused core error tests, CPU tensor tests, feature-disabled
  compile/tests, enabled-backend checks where locally available, strict Clippy,
  formatting, and the selected locked/offline workspace gate.

### Conditional examples maintenance — accepted unsupported CLI combinations

- What: Reject or implement example CLI branches that currently accept an
  option/model combination and later reach `todo!` or `unimplemented!`.
- Why: These are user-facing binaries; unsupported Flux quantized-dev,
  LLaVA conversation modes, MusicGen decoder masking, and non-tiny quantized
  Whisper choices should fail during argument/config validation rather than
  after downloads or model setup.
- When: After combined-overlay 0.2.0 publication; take one example per slice,
  and require a pinned model/reference before implementing numerical behavior.
- Where: `candle-examples/examples/flux/main.rs`, `llava/main.rs`,
  `musicgen/musicgen_model.rs`, `whisper/main.rs`, and
  `whisper-microphone/main.rs`.
- How: Add a no-network validation regression for each accepted unsupported
  combination, move rejection ahead of API/download work, and implement only
  branches with authoritative fixtures. Do not share abstractions merely
  because the panic spelling is similar.
- Done when: Each selected CLI either performs its advertised mode correctly
  or returns an actionable pre-I/O error, and its source has no reachable
  placeholder branch for accepted input.
- Verification: Focused no-network argument/config tests, the selected example
  check/test, warnings-denied Clippy, formatting, and the locked/offline
  workspace gate.


---
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-attempt | change=route inert successor preparation after admission stop
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-successor | change=route the held CPU trace to the prepared MoE packet
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-cpu-trace | change=route the offline query projection replay
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-offline | change=route the next query schedule replay
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-schedule | change=route the retained executable for the next replay-only packet
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-query-replay | change=route the pending key projection gate
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-layer2-key-replay | change=route the pending value projection gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-replay | change=route the value probe import correction and replay gate
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-recovery | change=route the next normalization replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-qk-norm | change=route the next rotary replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-rope-closeout | change=route the retained RoPE admission stop
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-rope-replay | change=route the next causal attention checkpoint
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attn-values | change=route the next attention output projection
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attn-output | change=route the next MoE normalization replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-ffn-norm | change=route the next MoE router projection replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-gather-closeout | change=route the next raw expert-weight sum replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-raw-sum | change=replace the raw sum replay pointer with the row-1 accumulation trace
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-maintained-reduction | change=record scoped CPU reduction and pending exact replay
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-replay | change=record exact raw sums and the classified denominator
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-router-normalized | change=record exact engine-specific normalization and queue expert projections
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-gate-up-repack | change=route the next isolated check to expert SwiGLU
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-swiglu | change=route the next isolated check to expert down
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-q6k-down | change=route the next isolated check to expert weighting
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-weighting | change=route the next isolated check to the expert merge
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-expert-merge | change=route the next bounded work to maintained attention
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-review | change=replace the stale attention baseline task with the selected trace
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-qk | change=route the next step to the F32 dot schedule comparison
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-qk-dot | change=route the next step to downstream attention with shared scores
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-shared-scores | change=route the next step to connected layer-2 preparation
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-connected-prep | change=select review of the inert connected CPU comparison
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-connected-attempt | change=route the first unexplained connected value to the MoE queue
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-channel1 | change=route the full attention comparison to the MoE queue
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-attention-all-shared | change=route the remaining value accumulation trace to the MoE queue
AI-edited: 2026-11-14 | agent=Codex/root | task=lfm2-moe-layer2-value-reduction-channel8 | change=route the full value reduction to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=lfm2-moe-layer2-value-reduction-work | change=route the replay-only handoff to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-replay-only-prep | change=select review of the exact inert packet
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-value-replay | change=return the next MoE step to connected layer 2
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-prep | change=select review of the exact connected packet
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-ffn-norm-cross | change=route the next inert connected packet to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-norm-prep | change=select review of the inert packet with both normalization controls
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-stop | change=route the first router logit difference to the MoE queue
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-router-cross | change=route the next inert packet with both verified router controls
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-prep | change=select review of the sealed router successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-router-review | change=point to the reviewed packet and authorization gate
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-sigmoid-stop | change=hand off the shared-input sigmoid comparison
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-sigmoid-cross | change=route the inert successor with both sigmoid controls
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-sigmoid-dropin | change=route the sealed successor through review before dispatch
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-bias-stop | change=hand off the first selection-score difference
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-selection-bias-cross | change=route the next inert packet with both selection-score controls
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-bias-recheck | change=order native gather proof before connected preparation
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-up-seal | change=point to review of the sealed gate-plus-up successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-up-review | change=select the held two-lane SwiGLU verification
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-swiglu-cross | change=point to the two-lane expert-down replay
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-down-cross | change=point to the inert SwiGLU and down successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-connected-down-seal | change=point to review of the sealed SwiGLU and down successor
AI-edited: 2026-11-15 | agent=Codex/root | task=moe-down-seal-review | change=route held execution of the exact reviewed successor
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-review-cleanup | change=retire completed Bonsai gates and select the scoped delivery review
AI-edited: 2026-11-29 | agent=Codex/root | task=bonsai2-supplier-candidate | change=record the exact clean-source proof and route guarded delivery
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-mixed-runtime-publish | change=save the scoped packed CPU, evidence and parity handoff
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-w3-cpu-parity | change=point to the remaining single-w3 follow-ups
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-cap-admission | change=link the resealed CPU closeout to the remaining LFM3 queue
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-review-cleanup | change=route to the synthetic recovery exchange and the blocked CUDA gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange | change=route to the remaining GenUni producer handoff
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-cpu-dispatch | change=advance the 24B queue to exact-artifact CPU qualification
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-dense-down-replay | change=advance the selected gate to a fresh source-bound CPU successor
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-r21-cpu-qualification | change=close the CPU run and queue source review and packed CUDA proof
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-r21-source-scope | change=bind local proof and the separate CPU code candidate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-components | change=record packed CUDA component proof and production gate
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qad-q2-contracts | change=prioritize clean CPU qualification and the maintained CUDA packet
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qualification-recheck | change=queue the sealed clean CPU run and the CUDA launch gate
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-cuda-work | change=record bounded qualification progress
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-successor-cuda-owner | change=close clean CPU parity and bind the CUDA admission path
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-qad-q2-guards | change=record exact CUDA and build provenance evidence
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-readiness-review | change=order CUDA admission and the rebound 230M packet
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-cuda-worker-admission | change=queue the exact successor and its separate slot approval
AI-edited: 2026-12-02 | agent=Codex/root | task=r13-w3-worker-admission | change=queue the verified-worker successor without consuming either packet
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-24b-cuda-arithmetic | change=queue arithmetic divergence localization after the consumed CUDA attempt
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-prefill-boundary | change=advance the CUDA queue to a scoped ShortConv projection repair
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-review | change=order encoding and reduction proof before connected qualification
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-shortconv-repair | change=record scoped CUDA projection proof and the next full arithmetic gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-arithmetic-successor | change=bind repaired CUDA candidate and approval gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-shortconv-publish | change=publish the scoped CUDA repair and exact packet preparation
AI-edited: 2026-12-10 | agent=Codex/root | task=closeout | change=link the Qwen4 compression queue
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=link the verified Qwen4 census and source gate
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=link the expert-103 screen and control gate
AI-edited: 2026-12-11 | agent=Codex/root | task=closeout | change=replace the completed Qwen4 CPU study with active runtime follow-ups
