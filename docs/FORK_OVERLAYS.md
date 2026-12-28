# Candle Fork Overlay Registry

This fork keeps reusable framework changes in Candle while preserving the
review and release identity of each independently promoted feature family.
The registry is the authority for overlay ownership; it is not an application
integration plan.

## Symbio product direction

Decision `SYMBIO-COMPOSITION-2026-11-19` records the operator's composition
direction. [GenAce's product direction](https://github.com/Shoozes/GenAce/blob/main/docs/dev/product/SYMBIO_PRODUCT_DIRECTION.md)
owns the shared rationale and cross-repository decision history. This registry
continues to own Candle's overlay and dependency boundaries.

GenAce is the architecture hub and intended full consumer of the Symbio
components, not a runtime dependency required by every product. EdgeSymbio is
both a reusable Rust backend and its own standalone local chat/RAG/session
application. Smaller products select only the capabilities they need and own
their UI, domain state, packaging, startup, shutdown, and recovery.

For example, a contained Windows voice application may select EdgeSymbio plus
SymbioVoice and optionally add a qualified Candle-backed local text profile.
The product supplies or provisions its selected runtime libraries and model
assets. It need not package llama.cpp, require a user-installed Ollama/llama.cpp
service, or include GenAce, symbio-code, RAG, diffusion, or the entire family.
An API is an interface choice; local text and explicitly selected hosted text
are separate provider choices. A voice engine using another selected runtime
does not acquire a Candle dependency merely because it belongs to Symbio.

Candle owns reusable model implementations, tensors, kernels, formats, loaders,
tokenizer/runtime semantics, and their focused compatibility evidence. It does
not own the application's launcher/TUI, UI state, product workflows, asset
installation, process supervision, or release package. symbio-code is a separate
Codex-based coding host; optional connections to Edge or media workflows do not
change Candle's dependency direction. Candle must not depend on its consuming
products.

### Future consumer-driven primitive work

- **Task:** Add or repair a generic Candle primitive only when a selected
  consumer demonstrates a concrete framework gap.
- **Why:** Shared model/runtime behavior belongs in Candle; application
  composition and installation policy belong with the consumer.
- **When / Where:** A bounded consumer handoff identifies the affected model,
  format, tokenizer, kernel, or runtime behavior and its existing overlay
  owner. Use that overlay's implementation, tests, status/TODO, and manifest;
  this record selects no new model batch or active implementation task.
- **How:** Reproduce the framework gap with the smallest useful fixture;
  implement the reusable primitive without importing consumer types; apply
  the existing overlay/source-publication gates; let each consumer choose an
  exact revision and qualify its own integration and package separately.
- **Done When:** The primitive's supported behavior and explicit failure cases
  are proven, its overlay ownership is recorded, and any adopting consumer
  holds its own source-bound acceptance without reversing dependency direction.

Selective Edge builds and packages remain consumer work. Compiled code,
included/installed assets, loaded residency, and active execution are distinct
facts; runtime opt-in alone does not prove build exclusion. This clarification
adds no overlay, API, dependency, asset, or runtime behavior. It changes no pin,
frozen release scope, existing proof identity, held LFM execution allowance, or
consumer qualification. Source publication remains separate from native model
execution and product/release/LTS acceptance.

## Baseline modes

The repository-wide verifier has two explicit baseline modes. Explicit
rolling-baseline mode checks the committed baseline-to-HEAD delta plus staged,
unstaged, and untracked candidate paths, and retains ownership from both the
current and baseline manifests so historic paths survive a rolling checkpoint.
The default upstream-baseline mode is exact-delta: it also rejects current
manifest paths absent from that upstream delta. Git path inventories are
NUL-delimited and use core.autocrlf=true with safe-CRLF warnings disabled so
native Windows and WSL report the same candidate paths.

## Registered overlays

| Overlay | Manifest | Current boundary |
| --- | --- | --- |
| LFM2-VL/MMProj | `docs/lfm2-vl/MOD_MANIFEST.md` | Proven model, loader, processor, fixture, and verification work; CPU hash-bound quantized-text adapter mechanics proven; real adapter qualification pending |
| Retained upstream compatibility | `docs/fork-compat/MOD_MANIFEST.md` | Public ug APIs, onig tokenizer selection, scoped CPU quantized execution options and ZIP tensor-reader compatibility. SNAC rejects unsupported rotary windows before loading weights. |
| SnapFlash-derived diffusion | `docs/snapflash/MOD_MANIFEST.md` | Generic SDXL LoRA transaction, controlled unsupported flash attention, residual/`text_time` conditioning and validated VAE channel construction/distribution |
| GPT-OSS experimental | `docs/gpt-oss/MOD_MANIFEST.md` | Packed CPU/CUDA interfaces and source-bound short-parity/2,080-token receipt; no new production claim from upstream sync |
| Qwen model compatibility | `docs/qwen35/MOD_MANIFEST.md` | Bounded Q8_0/F32 text admission, proven CPU parity, and scoped CUDA quantization under qualification. See the [Qwen4 CPU and CUDA profiles](qwen4/STATUS.md) and the [remaining LTS gates](qwen4/TODO.md). No Edge activation. |
| LFM3-Audio | `docs/lfm3-audio/MOD_MANIFEST.md` | Published finite CPU-F32 TTS/ASR and WAV repair; standalone LFM3 text has separate local frozen CPU/RTX 4090 proof |
| LFM2-MoE | `docs/lfm2-moe/MOD_MANIFEST.md` | Native fixtures and local frozen Q4_K_M production proof on Windows CPU and RTX 4090. [Candle qualification](lfm2-moe/STATUS.md). Edge passed the isolated CPU and RTX 4090 lifecycle. Candle published the reviewed supplier at `d510ec92`. Edge pin and lock adoption remain open. |

The repository-wide `scripts/verify-fork-overlays.sh` gate requires every
baseline-to-current path to belong to at least one registered manifest. Each
overlay-specific verifier may validate only its own paths, so unfinished work
in one overlay cannot silently become release evidence for another. Historic
registered paths remain valid across a rolling baseline while the verifiers
still reject missing manifest files and any new unregistered path. The live
union baseline is the pinned upstream integration commit
`9c1fcffaf956fcfd629fdddc9fc25adefb95c052`. The published
[`candle-overlays-mvp-0.2.0`](https://github.com/Shoozes/candle/releases/tag/candle-overlays-mvp-0.2.0)
snapshot at `9a7c65c2` retains its frozen five-overlay base `c68b2499` and
original expectations. The earlier `6f74e7c`
two-overlay candidate is historical and explicitly superseded in the release
contract. Its old inputs are not the current writer's expectations.

The `candle-overlays-mvp-0.2.0` closeout admits only build or verification
fixes, reproducibility and packaging changes, release metadata, distribution
security fixes, and documentation corrections that reflect actual behavior.
Its exact scope and non-goals are frozen in
`docs/releases/CANDLE_OVERLAYS_MVP_0.2.0.md`.

## Dependency direction

The permanent direction is:

```text
SnapFlash-Server experiment
    -> generic Candle primitive
    -> SnapFlash-Server reconsumption
    -> EdgeSymbio product acceptance
```

For LFM2-VL it is:

```text
Candle implementation -> EdgeSymbio integration -> optional SnapFlash use
```

For the experimental GPT-OSS path it is:

```text
Candle CPU reference -> packed CUDA proof -> independent EdgeSymbio review -> owner-admitted checkpoint proof
```

GPT-OSS remains an experiment and must not change the maintained Q8 product
default or be treated as a production model integration until its external
checkpoint, tokenizer, and numerical receipts are independently admitted. The
sync CUDA result is bounded synthetic evidence on one named local device.
Existing short-parity and 2,080-token model receipts retain the source identities
in `docs/gpt-oss/STATUS.md`; they are not new sync or cross-device claims.

## Coordinated progress

The table is the concise cross-repository lineage map. Detailed implementation
and verification narratives live in each repository's history/proof records;
later branch heads do not relabel the acceptance revision shown here.

| Order | Repository | Focused result | State / release condition |
| --- | --- | --- | --- |
| 1 | Candle | Overlay registry plus public LFM2-VL hybrid loader | Complete and published at `c0fb3a9fe098e50d07ec1b749c77015d7bd8d9a5` |
| 2 | EdgeSymbio | Exact-revision pin plus separate proof-only 450M CPU/F32 LFM2-VL lane | Complete and published at `d535a4f56f5a8e06407cb4b8f5be0df7f3121327` |
| 3 | Candle | Generic three-component SDXL LoRA transaction | Complete and published at `37584ecd2738ba1eb4ec4c1ab218667681f54973` |
| 4 | SnapFlash-Server | Reconsume Candle LoRA and delete duplicate tensor/transaction code | Complete and published at `6e64320fe26e7c3be91262bc0dac99ce53f4c628` |
| 5 | EdgeSymbio | Reconsume Candle LoRA and add both SDXL text encoders | Complete and published at `633f774a3690df5a8a35b6cac000df4b390316d5` |
| 6 | SnapFlash-Server | Adopt typed immutable runtime context, retained-file checks, and completion-last publication | Complete and published at implementation `d66c1c35158aca7b37e6e1d82e527334b209d93a`; proof-record head `b83db70ba4027535e4e55f6509e6011feeead850` |
| 7 | Candle | Evaluate and harden the existing ControlNet residual hook | Complete and published at `95ac9ff815fbac4f252b4ef6780b5e4a7843f328`; model-level numerical parity remains the separate INT-5 fixture gate |
| INT-5A | SnapFlash-Server | Reject unsupported official-style attention/`text_time` inventories before payload load or mutation | Complete and published at `9bc58ccaef77e7ceac0ab4e75a1a4c93acc1cdff` |
| INT-5B | Candle | Add opt-in generic SDXL pooled-text/time-ID addition conditioning | Complete and published at `ba1e8acc142c4683995e4cdbc8b1d933c81e96c6` |
| INT-5B.1 | Candle | Match Diffusers' F32 timestep projection and lower-precision learned-MLP cast order | Complete and published at `aed7f062bbfb825675efaf21c98029983312d336` |
| INT-5C/D | SnapFlash-Server | Consume the public conditioning hooks, implement the faithful ControlNet graph, and prove tiny differential plus installed Canny/Depth behavior | Complete and published at `b90f7c6bb76f1d73c70cd69e483fdfb1278de4ca` |
| REL-8A | Candle | Expose deterministic named-component LoRA write failure only to opted-in consumer tests | Complete and published at `1660f9fca8d6c8eb70937791e796203527f7be26` |
| REL-8B | SnapFlash-Server | Repin the exact six-package graph and prove later-component rollback through the application wrapper | Complete and published at `a6eaffb3f4ffdc465192dd293c61ed0ae7a4ca95` |

Detailed current completion conditions live only in the owning repository's
active TODO. This table preserves order and state without duplicating those
implementation contracts.

Candle must never depend on EdgeSymbio or SnapFlash-Server. Candle owns model,
tensor, loader, preprocessing, scheduler, and mutation primitives. It does not
own application request schemas, HTTP or Tauri types, queues, filesystem
policy, resource brokers, proof-report schemas, licensing allowlists, or
product-specific names.

The compatibility overlay owns the ZIP workspace/lock dependency hunks and
its new focused Summary Bank route. NPZ/PyTorch filename adaptation and archive
regressions are exclusively compatibility-owned; model math and consumer
qualification retain their existing owners.
It also owns compatible root-lock HTTP/TLS/certificate/Tokio security patch
hunks and `docs/fork-compat/DEPENDENCY_SECURITY.md`. Frozen consumer revisions
and release receipts are not changed by current root-lock maintenance.

## Shared-path registry

LFM3-Audio owns its new model registry entries, direct RustFFT dependency edge,
private feature-only LFM2 encoder body/window mask and their reuse regression,
and current routing/overlay records. Ordinary LFM2 behavior and public APIs
remain unchanged. The frozen five-overlay 0.2.0 release is
unchanged; new audio implementation is a separate local capability.

The GPT-OSS overlay owns the characterization and capacity example/control additions to
`.tools/verify-before-push.ps1`; existing LFM2-VL verification steps retain their
ownership. Its Summary Bank edits route the new harness and move current GPT
status out of the bounded synthetic-oracle group. With the separate native
audio and MoE additions, the current inventory has seven overlays and 37
registered shared paths. The verifier reports the exact current union; frozen
five-overlay release inventories are unchanged.
GPT-OSS owns the
optional stop-event and regression hunks in the shared bounded Job helper/tests;
LFM2-VL retains existing execution/limits. Frozen inventories
and historical release identities are unchanged. LFM2-VL and diffusion jointly
own the current release writer/tests/expectations; LFM2-VL owns their native
gate invocation and current source-release records. GPT experiment arithmetic
and consumer pins are unchanged.

An overlapping path must be listed here before two overlay manifests may claim
it. Every change to such a path must state which overlay owns each hunk and
must pass both affected focused gates plus the repository-wide overlay gate.

<!-- shared-paths:start -->
- `candle-transformers/src/models/quantized_lfm2/lora.rs`
- `candle-transformers/src/models/quantized_lfm2/shortconv.rs`
- `candle-transformers/src/models/lfm2/layers.rs`
- `candle-transformers/src/models/quantized_lfm2.rs`
- `candle-transformers/src/models/lfm2.rs`
- `candle-transformers/src/models/lfm2/cache.rs`
- `candle-transformers/src/models/lfm2/model.rs`
- `scripts/tests/test-verify-fork-overlays.sh`
- `.tools/verify-before-push.ps1`
- `candle-core/src/quantized/k_quants.rs`
- `candle-core/src/quantized/mod.rs`
- `candle-core/src/quantized/gguf_file.rs`
- `candle-core/src/quantized/cuda.rs`
- `candle-core/src/quantized/fast_mmvq.rs`
- `.gitattributes`
- `candle-core/tests/custom_op_tests.rs`
- `.github/workflows/rust-ci.yml`
- `.gitignore`
- `Cargo.lock`
- `Cargo.toml`
- `CHANGELOG.md`
- `candle-kernels/build.rs`
- `candle-kernels/src/ffi.rs`
- `candle-kernels/src/lib.rs`
- `candle-kernels/src/mmvq_gguf.cu`
- `candle-kernels/src/quantized.cu`
- `candle-examples/Cargo.toml`
- `candle-transformers/Cargo.toml`
- `candle-transformers/src/models/mod.rs`
- `candle-transformers/src/models/stable_diffusion/mod.rs`
- `docs/FORK_OVERLAYS.md`
- `docs/lfm2-vl/START_HERE.md`
- `docs/lfm2-vl/DECISIONS.md`
- `docs/lfm2-vl/STATUS.md`
- `docs/lfm2-vl/TODO.md`
- `docs/releases/CANDLE_OVERLAYS_MVP_0.2.0.md`
- `rust-toolchain.toml`
- `scripts/release/candle-overlays-mvp-0.2.0.expectations.json`
- `scripts/release/test-write-candle-overlays-receipt.ps1`
- `scripts/release/write-candle-overlays-receipt.ps1`
- `scripts/verify-fork-overlays.sh`
- `scripts/lfm2-vl/run-bounded-oracle.ps1`
- `scripts/lfm2-vl/test-bounded-oracle.ps1`
- `summary_bank.json`
<!-- shared-paths:end -->

LFM2-MoE is the seventh independent overlay. It owns the new native/GGUF model
modules, synthetic oracle, local example and capability documentation. Its
shared hunks expose opaque crate-private LFM2 mixers, register the two model
modules and update current routing/ownership records. Existing dense behavior,
D1 acceptance, frozen release inventories and consumer pins are unchanged.

Shared registration permits coexistence; it does not let one overlay claim
another overlay's implementation or proof. Generic public names are required
in Candle. `Snapflash*`, EdgeSymbio report types, application paths, and
product policy remain outside the framework API.

Fork compatibility owns the CPU execution selector, checked generic matmul
boundaries and tiled/row-wise selection in `quantized/k_quants.rs` and
`quantized/mod.rs`. Qwen3.5 retains the independent GGML activation rounding
scope; LFM2-VL retains strict native Q8/F32 execution and accounting. Explicit
generic modes cannot bypass native CPU admission. Inherited upstream tiling and
normalization fixes are source integration, not separate overlay ownership.

The Qwen3.5 overlay owns only the scoped GGML Q8_0 activation parameter added
to the existing MMVQ F32 declaration in `candle-kernels/src/ffi.rs`; GPT-OSS
retains its independent declarations and qualification.

LFM2-MoE owns the Q4_K CUDA matrix-matrix Q8_1 activation sum correction
in `quantized/cuda.rs` and `candle-kernels/src/quantized.cu`, plus the
Q4_K DS4 launcher and dispatch in `mmq_quantize.cu`, `ffi.rs`, and
`fast_mmq.rs`.
LFM2-MoE also owns the explicit CUDA Q8_K projection entry points for
Q4_K and dense Q6_K in `quantized/mod.rs` and their shared dispatch in
`quantized/cuda.rs`.
LFM2-MoE also owns the batched CUDA Q8_0 ShortConv input projection,
its ordered reduction and scoped F32 dispatch in `fast_mmvq.rs`,
`mmvq_gguf.cu` and the corresponding `ffi.rs` launcher. The generic
MMVQ and MMQ dispatch retain their existing ownership.

The Qwen overlay owns the opt-in single-row GGML-order Q4_K CUDA fold in
`candle-kernels/src/quantized.cu` and its scoped dispatch in
`quantized/cuda.rs` and `quantized/mod.rs`. LFM2-MoE owns the existing
Q4_K and Q6_K activation kernels and the default dispatch.

The LFM2-VL overlay owns d1's call-scoped native-Q8 admission and dispatch
accounting hunks in `quantized/mod.rs` and `quantized/cuda.rs`. Qwen3.5 retains
its independent GGML activation scope and kernels. D1 rendering and consumer
neutral session behavior belong to `candle-vlm`; applications own process and
resource admission, studies and package/pin provenance. Its CPU parity and CUDA
qualification boundary is recorded in `docs/lfm2-vl/D1.md`.
Its opt-in direct-F32 Q8 kernel is registered in `candle-kernels/src/lib.rs`;
existing module identities and ordinary quantized dispatch remain unchanged.
LFM2-VL owns CPU single-row column scheduling in `native_q8_cpu.rs`: large
one-row projections share immutable Q8 blocks/F32 inputs across disjoint
output tiles; the existing dot/reduction order and multi-row reuse remain.
LFM2-VL owns the four-row CUDA reuse dispatch within that strict native-Q8 branch;
the one-row kernel and Qwen's separate MMVQ/MMQ branch retain their behavior.

## Review contract

1. Add a path to exactly one overlay manifest before staging it.
2. If two overlays genuinely touch the same path, register it above and list it
   in both manifests.
3. Run the affected overlay verifier independently.
4. Run `bash scripts/verify-fork-overlays.sh` before publication.
5. Never move or reuse the immutable `lfm2-vl-mvp-0.1.0` tag for a composite
   runtime release.
6. Create any future composite consumer/runtime tag only after both consumer repositories pin
   the same exact Candle revision and pass their local acceptance gates.

That joint-consumer condition does not gate an independent overlay source
release. Each consumer keeps the dependency tuple it actually qualified;
publishing a newer Candle source snapshot does not require a consumer repin.

---
AI-edited: 2026-11-10 | agent=Codex/root | task=lfm2-moe | change=register independent capability ownership and proof routes
AI-edited: 2026-11-17 | agent=Codex/root | task=moe-cuda-shortconv | change=bind the crossed replay and Q4_K activation sum correction
AI-edited: 2026-11-18 | agent=Codex/root | task=moe-candle-qualification | change=align the overlay registry with the frozen CPU and CUDA result
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-shortconv-publish | change=publish the scoped CUDA repair and exact packet preparation
AI-edited: 2026-12-11 | agent=Codex/root | task=qwen4-hybrid | change=register the Qwen4 hybrid path and shared CUDA module registry
