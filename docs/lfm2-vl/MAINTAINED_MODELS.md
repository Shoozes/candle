# Maintained model support

## Current fork support

The [live registry](../FORK_OVERLAYS.md) has seven source overlays. The
[frozen 0.2.0 contract](../releases/CANDLE_OVERLAYS_MVP_0.2.0.md) covers five
at source `9a7c65c2`. Its inventory, evidence and release assets keep their
original identities.

| Capability | Weight storage and execution | Tested boundary and evidence | Support |
| --- | --- | --- | --- |
| LFM2.5-VL / MMProj | Native safetensors, hybrid and compatible GGUF load paths; Windows CPU first with scoped CUDA proof | The [VL parity ledger](PARITY.md) binds model, tensor, processor, context and backend claims. Native 3B and official 400M Q8 production proof have separate open gates. | Maintain the proven loader, processing and forward contracts. |
| LFM2 d1 text-only | Quantized GGUF with explicit Q8Rows or default DenseF32 embedding lookup; F32 lookup on Windows CPU/CUDA | Source `7568791a` t01 uses 4,096-token admission and source-bound logit/decision parity. [Loading contract and receipts](D1_LOADING.md). | Maintain the typed finite-choice and usage API. Broader adviser usefulness stays unqualified. |
| Finite LFM3-Audio | Native CPU F32 TTS/ASR and LiquidCodec | Source `87e13046` covered the finite cache/depth, codec and speech cases. WAV padding repair published at `a213f04f`. [Audio scope and receipts](../lfm3-audio/STATUS.md#finite-cpu-f32-audio). | Maintain the proven finite supplier slice. Consumer lifecycle proof stays with its owners. |
| Standalone LFM3-1.7B | BF16 safetensors, F32 execution on Windows CPU and RTX 4090 | 33- and 354-token cases, 256-token window crossed, context 384, chunk 16. Six runs, four comparisons, exact top IDs, selected error at most 0.001, clean Job release. [Checkpoint and binary identity](../lfm3-audio/STATUS.md#standalone-lfm3-17b-qualification). | Locally qualified for this frozen scope. GGUF, lower precision and other checkpoints remain outside it. |
| LFM2-MoE | Native safetensors fixtures and mixed Q4_K/Q6_K GGUF with F32 execution | One Candle executable matched pinned CPU at all 32 frozen Unicode and arithmetic positions across Windows CPU and RTX 4090. Sampled logit deltas were finite, and all four candidate Jobs released. [Qualification status](../lfm2-moe/STATUS.md). | Candle published the supplier at `d510ec92`. Edge passed isolated CLI/API qualification on both devices and owns the remaining pin and lock adoption. [Owning queue](../lfm2-moe/TODO.md#remaining-gates-in-order). |
| Qwen3.5 GGUF | Q8_0/F32 text | [Source-bound compatibility evidence](../qwen35/MOD_MANIFEST.md) scopes CPU proof and CUDA quantization. | Maintain the proven compatibility surface; broader production and performance remain separate. |
| Qwen3.8-27B GGUF | Pinned Q4_K_M text and BF16 image pair | [Published vision qualification](../qwen35/VISION.md#published-runtime-qualification) covers Windows CPU and the RTX 4090 decoder with the host encoder. | Preserve the exact artifact and source binding for any delivery. |
| LiquidAI d1-2B | Native Windows CPU and RTX 4090 decision scoring, including an opt-in BF16 path | [Development and held-out results](../lfm3-audio/STATUS.md#d1-2b-text-decision-qualification). | Experimental. Autonomous decisions and training remain on hold. |
| Qwen4-35B-A3B text | BF16 CPU and bounded GGUF CPU/CUDA profiles | [Exact profile limits and measurements](../qwen4/STATUS.md#current-boundary). | [Formal timing qualification](../qwen4/TODO.md) requires independent evidence of CUDA copy execution. Shared-desktop runs are diagnostic. |
| GPT-OSS | Packed quantized CPU/CUDA | [Source-bound short parity and 2,080-token capacity proof](../gpt-oss/MOD_MANIFEST.md). | Experimental. Long-context, coding and consumer routing need their own gates. |

The compatibility and diffusion overlays maintain the existing ug, onig, ZIP
and SDXL contracts scoped by their [registered manifests](../FORK_OVERLAYS.md).
Preserve documented public Rust APIs, CLI behavior, loader defaults and formats
within supported slices. Use a focused regression for a compatibility or security
backport and record its affected source, scope and native evidence. A backport
uses an explicitly selected forward commit on the intended line and the guarded
publication gate. Published tags and their assets remain fixed. There is no
separate LTS branch, support period, or automatic consumer adoption in this contract.

### Evidence lookup

Owners retain receipts under their configured `Compact_Evidence/candle/runs`
root. The run name and SHA-256 identify the same receipt when the local drive
letter differs.

| Result | Run and receipt | SHA-256 |
| --- | --- | --- |
| LFM3 frozen qualification | `lfm3-standalone-resource-gated-20261117/terminal-audit.json` | `6115f8647a996277e0570e709d7ae2ffd41a31d8c7868262073e97b16c05afe6` |
| MoE frozen Candle CPU and RTX 4090 qualification | `lfm2-moe-arithmetic-mixture-ablation-20261118-remaining/qualification-audit.json` | `b6352c96c78767d0ca5f7195636bd5ee901b83ce3b83bb6128b3027845846e38` |
| Predecessor MoE arithmetic result | `lfm2-moe-layer2-sigmoid-cuda-20261118/production-verified/terminal-audit.json` | `0f1354958d2d39d88124cbd230624480d2d786bf72a283165971f41a195319e5` |
| Predecessor MoE Unicode result | `lfm2-moe-sigmoid-unicode-ram34-commit36-20261118/terminal-audit.json` | `57d1560e04d7af139e26c49be34932fd2507719b3903853d735f01e27005794e` |
| Layer-2 MoE Q/K/V replay | `lfm2-moe-layer2-qkv-dropin-20261118/summary.json` | `18c042ae5af9f6227645f593f23607e4d2fa6d0511d00dc1e8841c35f62dadd3` |

### Focused native Windows development checks

Use PowerShell 7 and MSVC. Rust commands use `--locked --offline -j 2` during
focused work. Run `git diff --check` for each batch.

- Documentation and routes. Check changed links and current source/evidence
  references. Run `pwsh -NoProfile -File scripts/lfm2-vl/verify-summary-bank.ps1`
  when routes change. Run the overlay union when registered paths or ownership change.
- MoE. Run `cargo test --locked --offline -j 2 -p candle-transformers --lib lfm2_moe`
  and `cargo check --locked --offline -j 2 -p candle-examples --example lfm2-moe`.
  Repeat the touched GPU tests and example with `--features cuda` for CUDA changes.
  Run `python -B -m unittest discover -s tools/lfm2_moe -p test_compare_probes.py`
  for comparison logic. Use the [frozen protocol](../lfm2-moe/QUALIFICATION.md)
  for any separately granted production run.
- LFM3. Run `cargo test --locked --offline -j 2 -p candle-transformers --lib lfm3`
  and `cargo check --locked --offline -j 2 -p candle-examples --example lfm3-text --example lfm3-audio`.
  For CUDA changes, include the CUDA flavor. Run
  `python -B tools/lfm3/compare_probes.py --case CASE --reference REFERENCE --candidate CANDIDATE`
  on the retained relevant probe outputs.
- D1. Run `cargo test --locked --offline -j 2 -p candle-examples --example lfm2-d1`,
  then the [loading-contract checks](D1_LOADING.md) for affected text loading,
  logits or admission.
- Shared tensors or operators. Read [shared hunk ownership](../FORK_OVERLAYS.md),
  run the backend-specific operator checks, every affected owner's focused checks,
  and `bash scripts/verify-fork-overlays.sh`. Inventory success proves ownership;
  each selected behavior still needs its own test.

At source publication, `.tools/gitpush.ps1` runs the no-argument
`.tools/verify-before-push.ps1` gate on reviewed clean `main`.

## Historical implementation and parity, 2026-10-12

These are retained October 12 implementation/parity records. GenEye pin and
pending-work statements below describe that historical cohort. Current GenEye
packages bind `3200310f` and Candle `81e1aa28`; their finite CPU/CUDA d1 proof
passed under the closed `caa0c311` allowance. See
[current consumer qualification](D1_LOADING.md#geneye-consumer-qualification)
for exact source, evidence and remaining release gates. The t01 receipts below
remain bound to their original inputs and do not supply new image or LTS proof.

## Guarded proof-record closeout

The owner selected Closeout/Publish for the five parity/review documents on
native `main` at `7568791a`. Fresh `origin/main` matches that checkpoint, and
all five document hashes plus retained proof match `work-local-closeout.json`
at intake. The scoped commit preserves completed t01 qualification, review
dispositions and local gate results; no runtime or consumer source changes.
The record-saving task leaves TODO, with its final acceptance bound to the
guarded publication receipt: committed named paths, a successful native gate
and exact remote/local equality. The helper's matching
`artifacts/publication/last-push.json` owns the final publication commit/tree;
compact closeout is retained as `proof-records-publication-closeout.json`
under `artifacts/maintained-models/20261012-t01-7568791a/`.

The frozen t01 receipt still qualifies source `7568791a` and its original
binary; this documentation publication neither reruns nor relabels it.
Its eight-request allowance remains closed. Review/Work sections below retain
their pre-publication state. The next active gate needs the exact-base 2.6B
producer/Edge inputs; Qwen retained-model proof is conditional on its own
selected packet and fresh allowance. GenEye stays at `3fa7075e`. No production
inference, downloads, consumer activation, PR or release tag belongs here.

## Retained t01 text-loading qualification

After source publication at `7568791adbdffd7216a6882baf4a1259c6fe698e`, the
owner approved the fresh 17,629-byte packet with SHA-256
`46bd5f82bed0046e0f04f893c7aab6c04245a8072c7458a21785514ec0d7174a`.
Its rebuilt CUDA-capable release example is 65,862,144 bytes, SHA-256
`189608995f7d171fd0dd511b8d0516868acf8d3a3d93da8b80fceb3c7ac1df6e`.
Fifteen source bindings, the clean tree, five retained artifacts and frozen
t01/reference/lock identities were checked before every sequential launch.
The previous executable recovers exactly from its retained digest archive;
the original stale proposal is unchanged.

The four CPU variants passed first with bit-exact logits/answers and zero
readout error. Only then did the four CUDA variants run. The final comparator
passes all eight: maximum CPU/CUDA logit error `1.1444091796875e-5` against
`0.02`, readout error `5.792258422898655e-7` against `1e-6`. It also proves
pinned prompts, token IDs/aliases, question/option ordering, loaded-file
inventories and typed work counts. Each request reports 167 native text Q8
linears and 501 native CPU or CUDA Q8/F32 matmuls, with inactive dispatch zero.
Text-only reports no vision device/projector inventory; hybrid retains its
137 Q8 tensors and 27 original float matrices while forwarding no images.

Observed work is eight loads/eight requests, 24 language forwards, 6,232 input
tokens and zero vision forwards/output tokens. No extra model forwards,
warmups or retries occurred. Every 16 GiB/1,800-second native Job and both
phase wrappers exited successfully and released; the fresh allowance is
closed. Commands were `execute-approved.ps1 -Phase cpu`, the packet's CPU
comparator arguments, then `-Phase cuda` and final comparator arguments.
The executable/helper/source bindings, actual reports, tensor traces, GPU
identity, bounds and release are retained under
`artifacts/maintained-models/20261012-t01-7568791a/`; `qualification.json`
is the compact result, with `cpu-parity.json` and `cpu-cuda-parity.json` under
`d1-parity-packet/`. Keep raw traces/Job logs at the owning comparator's paths.

This is frozen t01 text parity, not image/long-context/general accuracy
qualification or an independent full-model logit oracle. GenEye retains
`3fa7075e`, and Qwen production proof needs its own selected finite allowance.
No downloads, training, consumer changes, commit or push occurred. WSL still
lacks its previously observed offline dependency; these records supply no
new portability result. The completed t01 item leaves TODO; remaining gates
keep their existing acceptance criteria.

## Review after retained qualification

Read-only review/recheck at `7568791a` plus the four local parity records
matches their previous closeout identities and the approved execution receipts.
Prior sentinel/reference, typed-accounting and Qwen failure-prefix findings
remain closed; no new runtime repair is required in the reviewed paths.
Cleanup corrects START_HERE's obsolete t01 selection and makes the remaining
five-document closeout explicit in STATUS/TODO. The historical sections below
preserve pre-qualification state; the t01 result above supersedes their open
qualification/rebinding instructions. No model run, commit or push occurred.

Current native review checks pass: seven comparator controls via
`.venv/Scripts/python.exe -B tools/lfm2_vl/d1/test_compare_text_loading.py -v`,
`cargo fmt --all -- --check`, and `cargo check --locked --offline -j 2
-p candle-core -p candle-nn -p candle-transformers -p candle-vlm`.
Summary Bank, LFM manifest, fork-overlay and `git diff --check HEAD` gates
also pass; inventories remain 214 LFM paths and 290 union paths. Prior CUDA,
strict Clippy and complete native-gate results retain their original source
identities; they were not rerun for this documentation-only cleanup.

## Dropin/Work local preparation

The selected five-record batch at `7568791a` has no remaining runtime
implementation item. Its accepted review fixes are verified complete; the
old pending t01/rebinding instructions are superseded. Targeted discovery
found no research-inbox file for this batch. The separate real-adapter gate
still needs producer/Edge inputs, and conditional Qwen proof remains outside
this selection.

`pwsh -NoProfile -File .tools/verify-before-push.ps1` passed natively with
`CARGO_INCREMENTAL=0`: locked/offline library/four-example checks, maintained
and example tests, strict transformer/d1 Clippy, layout/routing, six typed
receipt controls, overlay and whitespace gates. The seven text-loading
comparator controls also passed. The synchronous gate wrapper exited with
code zero and its recorded PID was verified released. Compact owned proof
is `work-native-gate.log` and `work-native-gate-owner.json` under the existing
`artifacts/maintained-models/20261012-t01-7568791a/` proof root.

The approved packet, qualification receipt and production executable still
match their original digests. No new production inference, download, consumer
edit, staging, commit or push occurred. Local prerequisites are complete;
the selected TODO stays unchecked until separately authorized commit and
guarded publication satisfy its unchanged Done When. The helper must replay
its gate on the eventual clean checkpoint; this dirty-tree gate is local
preparation, not a clean-source publication receipt. Prior CUDA/WSL proof
keeps its original scope; no new portability result is claimed.

## Historical guarded source closeout

The owner selected Closeout/Publish for the reviewed 35-file batch on native
main. Fresh public origin/main and local main both equal implementation
baseline `4c2dfaf3` at intake; all 35 source identities match the review
closeout, with no unrelated dirty or staged paths. The publication separates
d1 loading, Qwen recovery/projections, VAE admission and shared records into
scoped forward commits. Its exact final identity and native verification are
bound to `7568791a` by
`artifacts/maintained-models/20261012-publication/closeout.json`.
Existing original/review receipts retain their source identities and original
authorization statements. Current publication proof belongs under
`artifacts/maintained-models/20261012-publication/`.

Model-free readiness rechecks pass seven comparator controls and three pinned
t01 prompt/token/alias plans, with token counts 264/222/293 and zero model loads
or forwards. Only Qwen runtime and comparator hashes in the original proposal
are stale. This publication preserves proven source progress; it does not
close retained-model qualification. Rebuild/rebind the packet after the clean
checkpoint, then obtain fresh approval. Closed allowances stay closed, and
GenEye remains pinned to `3fa7075e`.

## Review/recheck and scoped repair

The 34-file candidate and ten saved logs match closeout receipt
`a4529186775efcdff314e3abc0a6b87fa4f8a0ca3438f3ecdc7d8f608715a809`
at review intake. Main stays `4c2dfaf3`; the full working candidate was reviewed,
not HEAD alone. Prior nonatomic/resolved image sentinel and common-mode prompt/
artifact-reference findings are closed. Independent Qwen/VAE inspection found
no new arithmetic, admission/cache recovery or VAE defect. Two new controls
reproduced a Qwen partial-trace regression and d1 receipt-accounting gap.

Qwen now emits each Sequential projection immediately. Grouped emits its
readable completed prefix if a later kernel fails, preserving the original
error without re-executing kernels. Failure tests cover FFN-up and recurrent-z,
empty/nonempty cache recovery and exact replay on CPU/CUDA. CPU passes nine/
four ignores and bounded CUDA twelve/ten ignores. The unchanged authored
sampling protocol replays at median 0.14620/0.09210 ms (Sequential/Grouped
recurrent) and 0.08135/0.06810 ms (FFN), 97/100 and 93/100 faster pairs;
all compared outputs remain bit exact. These are component results only.

The d1 comparator now derives input totals from all three token traces,
requires integer work/admission/dispatch counts and zero inactive-device
dispatch. Seven authored controls pass, including common incorrect totals,
boolean/float/null/string counters and existing pinned-reference rejection.
No production requests were used. The stale entry-point ordering, VAE route
description and original CPU count below are corrected. Review proof is
`artifacts/maintained-models/20261012-review/`; the two prior runtime sources
are retained once compressed by digest, preserving historical proof recovery.

The repaired source passes the complete native `.tools/verify-before-push.ps1`
gate: formatting, four locked/offline libraries and examples, strict CPU
Clippy, maintained and example tests, Summary Bank, module layout, typed
receipt controls, overlay union and whitespace. Strict affected CUDA Clippy
also passes (`cargo clippy --locked --offline -j 2 -p candle-transformers
--features cuda --lib -- -D warnings`). LFM/diffusion inventories
remain 214/21 paths; the union remains 290. Both retained runtime source
archives recover their exact original bytes. No WSL replay was repeated
because the prior offline `accelerate-src` dependency failure was unchanged;
that lane supplies no proof for this repair.

The original t01 proposal below remains immutable planning evidence but is
source-stale after these repairs. It cannot authorize execution. The next
selected task is a separately authorized clean checkpoint, rebuilt/rebound
packet and fresh bounded approval. GenEye stays pinned to `3fa7075e`.

## Original implementation proof

The accepted three-slice plan started on clean native Candle main at
`4c2dfaf3bd7a8e519c70db026a79c32e271c3a61`. Each focused gate preceded the
next slice. All changes remain local; commit/publication need separate task
authorization. GenEye retains Candle `3fa7075e` and its consumer/package gate.
No model downloads, training, provider activation or consumer edits occurred.
The complete native `.tools/verify-before-push.ps1` gate passed: formatting,
locked/offline four-crate and four-example checks, strict Clippy, maintained
tests, example tests, Summary Bank, layout, receipt controls and overlay union.
The independently affected LFM/diffusion inventory gates also passed.

D1 now has explicit text-only construction with DenseF32 default and explicit
Q8Rows. It consumes only language GGUF/tokenizer, constructs no vision stack,
rejects supplied/literal/resolved image sentinels before forwarding, and reuses
prompt/readout/counters/cache cleanup. CPU fixtures pass 24/two ignores,
CUDA 31/two ignores, CLI eight; both embedding modes match hybrid text
prompts, token IDs, logits, ordered answers and language work bit for bit.
The twelve source-bound Q8Rows load-only Jobs all completed/released with
zero forwards/tokens and no retries. Median total startup improves 14.6%
CPU/15.8% CUDA; peak Job memory falls about 808/817 MiB (CPU/CUDA) and retained CUDA
allocation by 832 MiB. See [individual measurements](D1_LOADING.md).

Qwen validates complete token/context admission before mutation, preserves
state on rejection and clears all recurrent/attention caches after admitted
execution failure or token-boundary cancellation. CPU cancel now shares the
hybrid contract. Sequential loading stays default; Grouped is opt-in and
shares input/output transfers while preserving individual Q8/F32 arithmetic,
observer order and reduction order. CPU tests pass eight/four ignores; bounded
CUDA ten/ten ignores. Every matched authored timing pair has bit-exact
outputs, with median improvements 37.4% recurrent/15.1% FFN. See
[the independent Qwen protocol](../qwen35/PERFORMANCE.md).

The diffusion overlay explicitly adopts the VAE path. Construction validates
nonempty positive channel layouts, normalization groups and checked latent/
decoder arithmetic. Gaussian parameters need a channel axis of positive even
width; splitting returns controlled errors. Three CPU tests cover malformed
inputs, tiny valid construction/encode/decode and unchanged mean/std/sampling.
Frozen combined-release receipts retain their original identities.

Owned proof is `artifacts/maintained-models/20261012/`: source/binary-bound
CUDA Jobs, frozen load/projection protocols, raw measurements once, process
release and the native gate log. Five authored comparator controls reject
wrong counts, nonfinite/different logits, changed/common-mode prompts, aliases
and artifact identities. The retained t01 packet performs no forwards during
preparation and needs a separately authorized clean checkpoint and fresh
approval before its eight-request/24-language-forward matrix can execute.
The pinned-reference comparator checks official prompt/alias/token inputs and
artifact admission; it does not claim an independent full-model logit oracle.
Qwen retained-model qualification has its own fresh-allowance requirement.

The pending packet is `d1-parity-packet/proposal.json` under that proof root:
16,137 bytes, SHA-256
`8b091f5f5102faafa0d63707e539d8cd678b0de0769b6b878c58d166778f747b`.
Preparation rehashes the five retained artifacts, binds the final release
binary and launcher, and verifies three official t01 prompts/IDs/alias groups
without executing a model. After the full native gate, supplemental CPU/CUDA
controls also pass exact context admission and cancellation after one question;
the current runtime sources are unchanged by that test-only addition.

WSL Codex-Compat has Rust 1.97.1, but the relevant offline replay is unavailable:
`cargo test --locked --offline -j 2 -p candle-transformers --lib qwen35`
fails resolving cached `accelerate-src` before compilation. No dependency
fetch or hosted substitute was used. Native Windows/MSVC is the primary lane.

---
AI-edited: 2026-10-25 | agent=Codex/root | task=review-recheck-cleanup | change=label retained maintained-model records and route current consumer proof

---
AI-edited: 2026-11-18 | agent=Codex/root | task=portfolio-dropin | change=document scope and focused development checks
AI-edited: 2026-11-18 | agent=Codex/root | task=moe-candle-qualification | change=put the passing frozen Candle result in the maintained matrix
