# Project Instructions

## Mission

Maintain Candle as an independent, accuracy-first local inference runtime and
compression research platform. Measure numerical correctness, task preservation
and resident memory on pinned profiles. Promote reusable findings into focused
fixtures and retain historical qualification at its exact source and assets.

Use [the fork direction and discovery index](docs/lfm2-vl/DECISIONS.md#d-0082--independent-fork-direction-and-discovery)
for cross-overlay work. [Overlay ownership](docs/FORK_OVERLAYS.md) and the
[maintained model matrix](docs/lfm2-vl/MAINTAINED_MODELS.md) remain authoritative
for source responsibility and support claims.

Use the capability owner first. Start with [LFM2-MoE](docs/lfm2-moe/STATUS.md),
[LFM3 audio](docs/lfm3-audio/STATUS.md), [Qwen GGUF](docs/qwen35/STATUS.md),
[Qwen4](docs/qwen4/STATUS.md),
or [GPT-OSS](docs/gpt-oss/STATUS.md). The overlay registry also routes
diffusion and fork compatibility. Use the linked queues for current gates.

### LFM2.5-VL overlay

Extend Candle 0.11.0 with correct, tested, config-driven LFM2.5-VL support, including:

- LFM2.5 text-model compatibility.
- Embedding-driven LFM2 prefill.
- SigLIP2 NaFlex packed-patch vision encoding.
- LFM2-VL pixel-unshuffle multimodal projection.
- Image placeholder expansion and embedding replacement.
- Native safetensors loading.
- Quantized GGUF text with split dense mmproj.
- Direct llama.cpp-compatible GGUF mmproj loading.
- CPU and CUDA verification after CPU parity is proven.

The complete technical specification is:

`docs/lfm2-vl/SPEC.md`

The execution sequence is:

`docs/lfm2-vl/START_HERE.md`

Cross-overlay ownership and dependency direction are defined in
`docs/FORK_OVERLAYS.md`. Read it before changing a shared path or promoting an
application-derived primitive into Candle. LFM2-VL evidence and any
SnapFlash-derived diffusion work remain independently reviewable.

For LFM2.5-VL work, load `workflow__lfm2_vl_start` before planning
or editing. For other capabilities, load their owner and focused group.

## Authority Order

For LFM2.5-VL, use this order when sources disagree. Other model overlays
pin references for their own model semantics, storage formats and numerical
contracts.

1. The pinned official Hugging Face Transformers implementation.
2. The pinned official LiquidAI model and processor files.
3. Golden tensor fixtures generated from the pinned reference environment.
4. Existing Candle 0.11 architecture and compatibility requirements.
5. mistral.rs as the primary Rust implementation reference.
6. llama.cpp as the GGUF, preprocessing, and independent parity reference.
7. MLX-VLM and Transformers.js as secondary independent references.
8. The written specification.

Document every material conflict in `docs/lfm2-vl/DECISIONS.md`.

## Baseline

- Model and compatibility baseline: Candle 0.11.0 at
  `31f35b147389700ed2a178ee66a91c3cc25cc80d`.
- Integration and publication branch: `main` on `Shoozes/candle`.
- Current upstream integration base: Candle main at
  `9c1fcffaf956fcfd629fdddc9fc25adefb95c052`. Historical release receipt
  baselines remain immutable; see `docs/lfm2-vl/UPSTREAM_SYNC.md`.
- Historical implementation branch: `feat/lfm2-vl-mmproj`; retain it as a
  checkpoint record rather than a second publication line.
- First checkpoint: `LiquidAI/LFM2.5-VL-450M`.
- Second checkpoint: `LiquidAI/LFM2.5-VL-1.6B`.
- First backend: CPU F32.
- Product/runtime priority: native Windows with the MSVC Rust toolchain.
- Portability lane: WSL2/Linux is a secondary replay and OS-agnostic compatibility check, not a product requirement.
- CUDA is optional until CPU parity passes.
- Native safetensors precede all GGUF work.
- Text-only LFM2 compatibility must remain intact.

## LFM2.5-VL Required Execution Order

Work only in this sequence:

1. Bootstrap and baseline verification.
2. Reference-source lock and fixture harness.
3. LFM2 text configuration and `forward_embeds`.
4. SigLIP2 NaFlex from preprocessed tensors.
5. Pixel unshuffle, projector, and composite native model.
6. Rust image processor and prompt expansion.
7. Quantized text plus split dense mmproj.
8. Direct GGUF mmproj loading.
9. Quantized mmproj execution.
10. CUDA optimization and broader stabilization.

Required execution items 1 through 9 are checkpointed (the repository's named implementation tags run through Phase 7). The active stabilization and production-parity boundary is recorded in `STATUS.md`; do not start a later production checkpoint or CUDA run before its stated predecessor is green.

## Engineering Rules

- Prefer the smallest correct change over broad architectural rewrites.
- Do not create a generic VLM framework before LFM2-VL works.
- Do not hardcode checkpoint names, hidden widths, token counts, layer counts, or image dimensions.
- Derive model behavior from normalized configuration.
- Use checked arithmetic for external dimensions and allocations.
- Return actionable errors for malformed images, configs, weights, and token spans.
- Do not silently truncate, pad, duplicate, or discard image features to force a count match.
- Do not silently fall back to text-only behavior.
- Do not use `unwrap`, `expect`, or unchecked indexing on external input paths.
- Preserve current Candle public behavior unless an explicit compatibility change is documented.
- Keep CPU builds functional without CUDA, TensorRT, or NVIDIA libraries.
- Add optional accelerator behavior behind existing or explicit feature gates.
- Do not add production dependencies without documenting why they are required.
- No placeholder implementations, fake output, skeleton production paths, or unproven success claims.
- Generated captions are not proof. Component tensor parity is required.
- Keep comments short and aligned with actual behavior.
- Keep source files focused. Split modules when responsibilities become distinct.
- Do not modify unrelated Candle architectures.
- Do not reformat unrelated code.

## Source and Licensing Rules

- Treat external implementations primarily as references.
- Prefer a fresh Candle-native implementation over copying large code blocks.
- When code is directly adapted, preserve required copyright and license notices.
- Record source repository, file, commit, and license in `docs/lfm2-vl/SOURCES.md`.
- Pin external revisions before using them as parity authorities.
- Never use an unpinned moving branch as a golden reference.

## Workflow Before Editing

Select the capability through [the overlay registry](docs/FORK_OVERLAYS.md)
and its Summary Bank group. Use its owning status, queue and tests.
For LFM2.5-VL, follow this sequence:

1. Read `AGENTS.md`.
2. Read `docs/lfm2-vl/SPEC.md`.
3. Read `docs/lfm2-vl/START_HERE.md`.
4. Read `docs/lfm2-vl/STATUS.md` and the first applicable item in `docs/lfm2-vl/TODO.md`.
5. Select the narrowest relevant `summary_bank.json` group and inspect that code.
6. State the task boundary and expected files.
7. Run the narrowest existing verification command that establishes the starting state.
8. Identify the exact acceptance gate.

When a safe ambiguity exists, choose the simplest path consistent with the specification and record the decision. Do not stop for cosmetic or naming ambiguity.

## Workflow After Editing

After every task:

1. Run `cargo fmt --all -- --check`.
2. Run targeted tests for the changed module.
3. Run targeted `cargo check` for affected crates and examples.
4. Run `git diff --check`.
5. Inspect the complete diff.
6. Update the affected capability's status and queue as needed.
7. Record new LFM2.5-VL architecture or compatibility decisions in `docs/lfm2-vl/DECISIONS.md`.
8. Update each manifest, history record, and `summary_bank.json` when its owned state changes.
9. Run the summary-bank and mod-manifest verifiers when routes or publication paths changed.
10. Run `scripts/verify-fork-overlays.sh` whenever overlay ownership, a shared
    path, or the baseline-to-current publication inventory changed.
11. Report exact commands, pass/fail status, blockers, and remaining work.

Do not report a test as passing unless it was executed in the current task.

## Verification Policy

Use focused verification during development and broader verification at phase gates.

For this fork, native Windows PowerShell/MSVC is the primary runtime and verification lane. Replay the relevant CPU gate in WSL2/Linux when practical to preserve portability, but do not use a WSL-only result as a substitute for Windows proof. Canonical Git lives in `C:\DevStuff\candle` (WSL path `/mnt/c/DevStuff/candle`); WSL does not own `main`. Missing native dependencies are a truthful blocked/skipped result and are not permission for an implicit network fetch.

Minimum Rust checks:

```bash
cargo fmt --all -- --check
cargo check --locked -p candle-core
cargo check --locked -p candle-nn
cargo check --locked -p candle-transformers
cargo check --locked -p candle-vlm
git diff --check
```

At relevant gates also check:

```bash
cargo check --locked -p candle-examples --example lfm2
cargo check --locked -p candle-examples --example quantized-lfm2
cargo check --locked -p candle-examples --example lfm2-vl
```

Do not hide pre-existing failures. Record them separately from failures caused by the current change.

## Model and Fixture Rules

- Do not commit production model weights.
- Do not commit Hugging Face caches.
- Do not download full production checkpoints during bootstrap.
- Every production download must record repository, revision, filename, size, and hash.
- Tiny deterministic fixtures belong under `tests/fixtures/lfm2_vl_tiny/`.
- Generated runtime output belongs under ignored `artifacts/`.
- Reference manifests must record package versions, model revision, processor revision, dtype, device, seed, and source image hash.

## Git Rules

- Never use destructive Git commands unless explicitly instructed.
- Do not reset, clean, force-push, rewrite, or discard unrelated work.
- Do not commit unless the current task explicitly requests a commit.
- Keep commits limited to one proven responsibility.
- Owner-reviewed work lands directly on `main`; do not open a pull request
  unless the owner explicitly changes this workflow.
- Create a checkpoint at a green phase gate when the current task authorizes the commit.
- Review staged files before committing.
- Canonical checkout is `C:\DevStuff\candle` on local `main` (WSL path
  `/mnt/c/DevStuff/candle`). Native Windows Git owns status, staging, commits,
  merges, and revision checks. Do not recreate `C:\DevStuff\candle-mods`. Do
  not attach the same named branch to a second worktree. See `START_HERE.md`
  and `docs/lfm2-vl/STATUS.md`.
- Before publication, fetch `origin/main`, preserve both histories through a
  reviewed non-force integration, rerun the local gate, and require a clean
  named `main` worktree.
- Push only after explicit owner authorization, using the Candle-owned
  `.tools/gitpush.ps1` and ignored `.tools/.secrets/gt.txt`. The helper
  requires a reviewed clean `main`, runs the native locked/offline gate, and
  publishes one exact fast-forward commit without staging or committing.
  Never use another repository's helper or force-push. Annotated
  `lfm2-vl-mvp-X.Y.Z` / `candle-overlays-mvp-X.Y.Z` tags remain a separately
  authorized action after remote `main` equals local `HEAD`. Never move an
  existing release tag.
- Never read, stage, or publish `.tools/.secrets/`; never use broad staging for this mod.

## Codex Task Scope

One Codex task should prove one focused result.

Good task:

- Normalize LFM2.5 feed-forward dimensions and add tests.

Bad task:

- Implement all LFM2-VL and GGUF support.

Subagents may perform read-only source comparison or test planning. Do not allow multiple agents to edit overlapping files concurrently.

## Status Handoff

`docs/lfm2-vl/STATUS.md` must always state:

- Current phase.
- Current baseline commit.
- Last green verification.
- Files currently under active work.
- Proven behavior.
- Known failures.
- Blockers.
- Exact next task.

The next Codex session must be able to continue from this file without reconstructing project history from chat logs.

Keep active tasks and their What/Why/When/Where/How/Done-when/Verification contract in `TODO.md`. Move completed details to `HISTORY.md`, recurring hazards to `FAILURE_LOG.md`, and never duplicate either into the summary bank.

---
AI-edited: 2026-11-03 | agent=Codex/root | task=upstream-sync | change=advance the live upstream base while preserving historical release authority
