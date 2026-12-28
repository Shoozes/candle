# LFM2.5-VL Completed Work History

Dated entries are historical. Current state: `STATUS.md`; active work: `TODO.md`. New maintained-model work: [2026-10-12](MAINTAINED_MODELS.md).

## 2026-12-03 - 350M paired Windows CPU study

Both owned Jobs completed on the four frozen cases and the offline scorer
reproduced their [paired result](LFM2_230M.md#paired-windows-cpu-result).
The retry retained the binary, inputs and memory cap after a clean BF16 timeout.

## 2026-12-01 - Startup and publication context replay

The seven default route files at Candle `9b0cfe17b0b8228fbfb98e3c04b93b0c60dfea1a`
totaled 250,204 Windows checkout bytes against the 262,144-byte limit.
The scripted range frames delivered 250,782 startup bytes and an 885-byte
follow-up for [the publication rules](MOD_MANIFEST.md#never-publish-from-the-local-worktree).
The pinned span is lines 288–301, including the trailing blank line.
Harness Bench `2e39c8999109780ae1ab24e462b32470c4f34e09` accepted the baseline
and replay with identical output. The omission failed coverage alone.
The duplicate failed repetition alone at 794 source bytes. The Windows
checkout budget and the scored packet budgets are measured independently.

Run from Candle with a local Harness Bench Git object store and a fresh
ignored evidence path:

```powershell
python -I -B scripts/lfm2-vl/replay-context-delivery.py --harness-git-dir C:/DevStuff/harness-bench/.git --out artifacts/context-delivery-replay
```

The full-span run retained the frozen source files, both packets, three
contracts and all four reports in `artifacts/context-delivery-full-span-20261201/`.
The `receipt.json` SHA-256 is
`fbcabe9bdccc05a9a3924b55defe9ecd701248349101a78692fe64239a952521`.
Harness Bench independently matched all eight source files to the same
Windows checkout bytes and reproduced the three verdicts for lines 288–300
with 792 repeated source bytes. Its closeout also replayed the retained
archive. [Independent qualification](D:/Compact_Evidence/harness-bench/runs/candle-publication-context-20261201-01/summary.json)
and [archive replay](D:/Compact_Evidence/harness-bench/runs/candle-publication-context-20261201-01/closeout.json).

## 2026-12-01 - Standalone 350M QAD export reproduced

The pinned Windows converter and quantizer accepted the official FP32 QAD
source and reproduced all 148 released payloads. The raw artifact includes
the converter's base-model metadata. Replaying the release header and
layout over the new tensors reproduced its official checksum.
[Conversion and prepared study](LFM2_230M.md#windows-conversion-result).

## 2026-12-01 - LFM2.5-230M paired replay and first w3 export

The offline replay added per-case BF16 comparisons and reproduced the prior
grades. The pinned layer-0 up projection exported to 573,440 packed bytes and
matched its independent reference exactly on the Windows CPU fixture. The
[experiment record](LFM2_230M.md#single-w3-projection-experiment) binds the
parent, payload, arithmetic and native Job. The conversion route also records
the separate 350M input pins and the 24B QAD-Q2 header inventory.

## 2026-11-30 - LFM2.5-230M CPU preservation and development comparison

The pinned BF16 paths and native packed Q8 passed same-weight Windows CPU
parity against independent F32 references. The four-lane compression table
and the BF16/QAD prompt comparison retain their own source-bound receipts.
The development repeat reproduced all 16 responses and grades. Both models
still fenced JSON and guessed missing room values. Eight new final cases
were frozen before launch and remain unrun. [Measurements and replay](LFM2_230M.md#output-contract-development-study).

## 2026-11-29 - SNAC rotary window admission

SNAC now rejects `attn_window_size` before loading weights. The old encoder
and decoder loaded optional attention weights, but their forward paths never
used them. Three constructor tests initially reached weight lookup. They now
return an actionable error, and the no-window convolution control passes
before and after the change. Native Windows library check and strict Clippy
passed. The four cases live in the [SNAC module](../../candle-transformers/src/models/snac.rs).

## 2026-11-29 - ViT positional interpolation error

The public ViT embeddings call now returns a Candle error with fixed-size usage
instructions when positional interpolation is requested. The baseline regression
reproduced the panic. On the repaired source, configured-size and rectangular
inputs returned the error, and the fixed-size batch still produced the expected
embeddings. The native ViT and TrOCR examples compiled offline. The maintained
library suite passed 578 tests with 18 ignored. Strict Clippy passed on the base
plus the ViT patch. Its live-checkout run reported three existing Qwen vision
lints.
[Local verification](D:/Compact_Evidence/candle/runs/vit-position-error-20261129/closeout.json).

## 2026-11-03 - Guarded upstream-sync source delivery

The owner's paired Closeout/Publish saves local merge `311d267b` and its five
official upstream commits, then closes the selected publication task in four
root records. Intake observed clean named `main`, an empty index, all 34 local
integration hashes matching the retained proof, and refreshed `origin/main`
still at `7b9b9a94`; no unrelated outgoing commit was included. Existing Summary
Bank routes cover the batch without regeneration.

Exact final commit/tree, the fresh clean-commit native gate, remote confirmation
and owned-resource disposition belong to
`D:/Compact_Evidence/candle/runs/upstream-sync-publish-20261103-311d267b/publication.json`.
Only that confirmed receipt establishes publication. No model run, package
build, installation, activation, consumer repin, hosted verification or release/
tag creation is included. Metal runtime remains unverified on Windows, and the
frozen release tags/assets and original numerical receipts retain their identities.

## 2026-11-03 - Local Candle 0.11.1 upstream integration

The owner selected the five official commits through `cfcbd718`, authorized
required dependency downloads and a verified local merge, and kept publication
held. Starting `main` was clean at `7b9b9a94`. The integration retains both
histories, ug/onig, scoped CPU quantized modes, CP437 tensor readers, pinned
Rust 1.97.1 and the original frozen release/consumer identities. Root ZIP is
9.1.3 with its required typed-path 0.13.0; no other third-party lock version
changes are selected. Live upstream verifiers use the new base, while frozen
release writer expectations keep their historical base and inventory.

The archive/tensor baseline passed 59 tests; targeted merged CPU archive,
serialization, PyTorch and tensor checks passed 65. Strict CPU library Clippy
passed. The exact merge identity, source hashes and final maintained gate are
bound by `D:/Compact_Evidence/candle/runs/upstream-sync-20261103-cfcbd718/summary.json`.
[UPSTREAM_SYNC](UPSTREAM_SYNC.md) records the conflict decisions and commands.
Metal MoE remains unverified on a supported macOS/Metal host. No model run,
package build, installation, activation, hosted verification or push is selected.

## 2026-10-26 - Scoped GenEye handoff record publication

The owner's paired Closeout/Publish selects only STATUS, TODO and HISTORY on
Candle's existing `main`, from published `27f24e9f`. Entry matched all three
reviewed file identities; the index was empty and no unrelated modified or
untracked path was present. A fresh fetch confirmed no incoming or outgoing
commit. The origin's equivalent HTTPS URL passes the helper's documented
destination normalization; no remote configuration changed.

This delivery records GenEye's admitted original acceptance, preserves the held
one-call CPU scope and separates its terminal finish line from later runtime,
usefulness and plugin acceptance. Failure closes only that allowance; unproven
criteria remain open. No Rust, fixture, dependency or Summary Bank change enters
the batch. The guarded helper reruns the required native locked/offline gate
against the clean candidate and confirms the exact fast-forward remote commit.
The final commit/tree, commands, exits, totals and remote result belong to
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/handoff-publication-20261026.json`.
Original review, admission, numerical and publication receipts are preserved.

Candle D1 maintenance and GenEye CPU LTS remain closed at their tested inputs.
Frozen `3200310f`/Candle `81e1aa28`, sealed packages, model/DLL inputs, owner edits
and closed allowances remain unchanged. No GenEye attempt, repin, package build,
real-model run, installation, activation, plugin change or release tag is
selected by this documentation publication.

## 2026-10-26 - GenEye original review admission and owned handoff

The human authorized Candle and GenEye to coordinate their own work against
the new architect pass-down. Candle maintenance stays closed at published
`27f24e9f`; its eight source identities and publication receipt match, and no
Rust, fixture, dependency, bank or numerical qualification change is needed.

Candle reopened its original accepted review from chat
`01a16c03-5275-7611-b75d-3165957a408c`, turn
`01a175e8-443e-7220-b110-50cbd1153230`, final message
`msg_000465f1166abc5d016adec26fa2888196ab64a70d4c25b674`.
The original was inline under a no-file-writes review boundary. Its UTF-8/LF
JSON body has 808 bytes, no terminal newline and SHA-256
`486ad1d1f2cebe6e8f3a0d6cab69a9fb1ca8f5d18267eb5132bcd90f2a2bf371`.
The full message has 1,755 bytes and SHA-256
`1b20d535a3a0adb93b819200a6052959fdea513cc0553bd83bf0de5c8461fc67`.
These are recovered original data, not a replacement verdict.

GenEye independently recovered both identities and admitted an exact create-new
copy to `packet-final/controller-review.json` under
`D:/Compact_Evidence/GenEye/runs/d1-corrected-packages-3200310f-20261025-cfbcd3fc/lts-preparation/feedback-adviser-20261025/controller-20261025/callback-cancellation-20261025/`.
The adjacent `review-admission-20261026/` retains original message/body,
`origin.json`, `admission.json` and the exit-zero Node 26.5.0 admission result.
The accepted packet `78d63154`, source `55bd67df` and approved PowerShell runtime
`2a6769a3` match. Only the review path now exists; all twelve other future paths,
including grant, resource admission, consumption and attempt outputs, are absent.
No fresh reviewer decision, resource admission or model start occurred.

GenEye owns its intake and APP_STATE/TODO/guide/bank/history updates. Candle
changes only STATUS/TODO/HISTORY to remove its stale next-step packet cycle and
record the actual held one-call CPU adviser proof. Completed CPU LTS 20/20,
controller fixes, frozen `3200310f`/Candle `81e1aa28` and previous allowances
stay closed. Plugin 110 deployment and twenty-case usefulness evaluation remain
independent later actions. Commit/push, builds, real-model runs, installation,
activation and plugin changes remain held for this reconciliation.

Candle's local metadata checks pass: `pwsh -NoProfile -File
scripts/lfm2-vl/verify-summary-bank.ps1`, Git for Windows
`bash scripts/lfm2-vl/verify-mod-manifest.sh`,
`bash scripts/verify-fork-overlays.sh` and `git diff --check`.
Three added local links/anchors resolve; all five other published candidate
files and Cargo.lock still match. The three record edits remain unstaged and
uncommitted. Native Rust, model and package checks were not rerun.

The subsequent read-only Review/Recheck matched those three records to their
prior identities, rechecked D1's cap/session path and confirmed the original
acceptance, packet, thirteen source/data inputs and approved runtime bindings.
The prior code findings remain closed; only the expected review path exists.
Cleanup corrects a queue-contract ambiguity: terminal completion of the single
CPU allowance is distinct from runtime qualification, and later plugin and
usefulness criteria leave that attempt's Done When. The original separate gates
remain required. A failed criterion stays unproven and creates no retry authority.
No runtime, source, route or dependency change is selected.

## 2026-10-25 - D1 scoped closeout and guarded publication

The owner's paired Closeout/Publish selects the eight reviewed D1 image-cap
paths from published `443f67c5` for one scoped commit on existing `main` and
guarded delivery to `Shoozes/candle` `origin/main`. Entry matched every file to
reviewed candidate `88cc9f6a2318ee936438ace7e920256b1ca06144c0e1e88a7f0bfe5f4078245a`.
Fresh native Git fetch confirmed no incoming or outgoing commits; the index was
empty and no unrelated modified/untracked path was present.

Closeout changes only STATUS, TODO and this history to reflect current delivery
authority. Rust, fixtures, Summary Bank and Cargo.lock retain their verified
bytes. The existing native gate's 592 passes/14 ignored and eight focused passes
remain source-bound; the guarded helper also requires a fresh native locked/
offline gate against the clean candidate commit before its exact fast-forward
push. Delivery outcome, command/runtime/exit, totals, candidate commit/tree and
remote confirmation belong to
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/publication.json`.
The helper's ignored `artifacts/publication/last-push.json` remains its own
publication receipt. Original regression, reference and review receipts are
preserved; no audit or advisory-database claim is refreshed.

The D1 component remains maintenance-complete for the current tested integration.
Edge's pending qualification and GenEye's ordinary VLM/usefulness work retain
their existing owners and gates. Frozen `3200310f`/Candle `81e1aa28`, packages,
release artifacts, owner files, caches and closed allowances remain unchanged.
Package builds, real-model runs, installation and activation remain held.
No deployment, release tag or consumer repin is selected.

## 2026-10-25 - D1 review recheck and consumer queue reconciliation

Read-only Review/Recheck inspected published base `443f67c5` plus the eight-file
local candidate `c7eb146fd6fd38118c2587f743a168f35a2d1e68c4b02e7a02cb7b4e76235227`.
All eight files matched the preceding pixel-cap closure. The original extreme
aspect-ratio defect is verified closed; the session caller, neighboring processor
tests, unchanged bicubic kernel and five frozen fixture identities reveal no new
blocking D1 defect. Cargo.lock remains unchanged. The eight focused and 592-test
native passes are reused at their recorded source; no native gate or audit was
rerun. Full-resolution RGB/intermediate allocation retains its documented limit.

GenEye's retained supplemental closure is complete at frozen `3200310f`/Candle
`81e1aa28`: independent index/package checks both pass 20/20. The 6,189-byte
`controller-20261025/supplemental-closure.json` has SHA-256
`a9f3842edaf931f4ee221947db620cb163a97e63e105b1afb810559d7224b638`.
Its bound index and canonical Windows artifact rehash unchanged. The separately
accepted 7,740-byte CPU adviser packet `78d63154` and its eleven modules/two data
files also match the prior review; all thirteen future output/authority paths
remain absent. This supplies no grant, fresh admission or model execution.

Cleanup changes only STATUS, HISTORY and TODO: security wording now reflects
the already published repair, the completed GenEye gap inventory leaves the
queue, and an inert ordinary dense CUDA VLM packet is the next consumer-owned
scope. Caller usefulness and CUDA LTS remain separate. Edge's bounded model-free
storage preparation retains priority; no consumer work is dispatched here.
No further Candle implementation batch is selected. Commit/push, package builds,
real-model runs, installation and activation remain held. Owner files, original
receipts, packages, caches and all closed allowances are preserved.

The follow-up source binding and exact final metadata checks are retained in
`D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/review-recheck-cleanup.json`.

## 2026-10-25 - D1 strict pixel-cap maintenance

The architect Dropin/Work selected one arithmetic repair from published base
`443f67c57a37178dd1bf39d7fc06eebaa1a2cc57`. A pure internal helper preserves
the square-root/floor result whenever it fits. Only oversized results shorten
the longer axis to the largest fitting integer; width wins a tie. Quotient
conversion, final area and source bounds are checked. The bicubic kernel and
all unrelated inference/API paths remain unchanged. Both `16x1`/`1x16`, cap four,
now fit four pixels; `2097152x1`, cap 1048576, now returns `1048576x1`.

The existing baseline image test passed before changes. New behavioral coverage
then failed four checks on legacy sizing, including both orientations and the
two-million-pixel reproduction. All eight focused tests pass after repair.
The pure helper exercises 567 dimension/cap combinations, zero-input refusal,
max-one, exact/below limits and u32/u64 boundary arithmetic without huge images.
Python 3.13.3 with existing Pillow 11.3 independently generated seven exact RGB
expectations, including normal landscape/portrait resizing. All five frozen
fixture hashes remain unchanged. The old `9x1`, cap-six golden expects seven
pixels: its original bytes are retained and tested as a resampler golden,
while corrected cap-six bytes are separately checked. [D-0074](DECISIONS.md#d-0074-enforce-the-d1-pixel-cap-without-changing-valid-resampling)
owns that compatibility distinction.

The unmodified `pwsh -NoProfile -File .tools/verify-before-push.ps1` passed on
native Windows Rust 1.97.1/MSVC in 122,672 ms, with two jobs and incremental
compilation disabled: 592 Rust tests passed, 14 ignored, and 197 release
assertions passed on each PowerShell host. Required library/example checks,
strict Clippy, model-free controls, formatting, layout, routing, overlays and
whitespace passed. Final record checks retain the exact source binding.
The new image-cap context route and parent route keep the existing 256 KiB
ceiling; no publication path or dependency was added.

Allocation inspection confirms image 0.25.10 `DynamicImage::to_rgb8` still
copies the full-resolution RGB image, and the horizontal intermediate uses
output width times original height. The output cap is not a peak-memory cap.
This concern is recorded without an allocation rewrite or an unsupported
measured-regression claim; caller resource admission remains unchanged.

The D1 component is maintenance-complete for the current tested integration,
and the completed cap item leaves TODO. Cargo.lock remains byte-identical
(`b7c0c561aaf0b193909317f41cb88910c04f7257d8fea4a71fa67708c836e735`);
the published security result remains bound to RustSec `21d909e4`, zero
vulnerabilities/unsoundness warnings and five visible unmaintained notices.
No audit, production-model, GenEye package/LTS, installation or activation run
was repeated. Frozen `3200310f`/Candle `81e1aa28`, closed allowances, numerical
evidence, releases and caches are preserved. Changes remain local and
uncommitted; commit and guarded publication require separate selection.

Compact red/green/reference, native gate and final source/diff proof are retained
in `D:/Compact_Evidence/candle/runs/d1-pixel-cap-20261025-d64863b3/`.

## 2026-10-25 - Compatible root-lock security closure

Dropin/Work selected the eight retained workspace vulnerability records at
published base `f1b002c3733da283c57aebddd317346f5751330b` plus the existing
eight-document cleanup. The incoming patch and file identities are preserved
in the named run. Six cached compatible patches update h2 to 0.4.16, rustls
to 0.23.46, rustls-webpki to 0.103.16, both root packages to 1.0.10 and Tokio
to 1.53.3. The last closes the existing Unix I/O-safety warning exposed during
the full audit. No manifests/features or runtime code changed. Only these six
version/checksum selections and the required webpki wrapper edge differ;
unrelated compatible resolver edge drift was restored and the locked graph
was verified stable. The lock retains 805 packages.

Cargo-audit 0.22.2 with unchanged RustSec DB
`21d909e4c8bd4e14c7aea58bf980c881a0053ab1` reports zero vulnerabilities and
zero unsoundness warnings, without ignores, target filters or network fetch.
Five unchanged unmaintained-package notices remain visible. Candidate lock
SHA-256 is `b7c0c561aaf0b193909317f41cb88910c04f7257d8fea4a71fa67708c836e735`.
The [security contract](../fork-compat/DEPENDENCY_SECURITY.md) records patched
advisories, acquisition callers, remaining notices and exact proof scope.

The unmodified native gate passed in 305,512 ms on Rust 1.97.1/MSVC with
two build jobs and incremental compilation disabled: 585 Rust tests passed,
14 ignored; both PowerShell hosts passed 197 release assertions. Library and
example checks, strict Clippy, model-free controls, formatting, module layout,
routing, overlay ownership and whitespace passed. Supplemental datasets tests
passed one unit test and two doctests; they call the Hub, and their request/cache
activity was not instrumented. They are not deterministic offline proof and
were not repeated. No Candle WSL or production-model run was performed.

The completed security item leaves TODO. The compatibility manifest now owns
26 paths (15 modifications/11 additions), and the five-overlay union contains
331 paths with 31 shared paths. The focused dependency-security route remains
within the existing context budget. Original GenEye proof, closed allowances,
published `81e1aa28`, package inputs and the other incoming handoff edits are
preserved. At the Work closeout, changes remained local and uncommitted;
package assembly, models, installation, activation and publication were held.
The owner subsequently selected Closeout/Publish for the 13 reviewed Candle
paths. Exact clean-commit verification and the confirmed remote result belong
to `publication.json` in the same run. Package/model execution, installation
and activation remain held; this delivery does not repin consumers.

The first guarded attempt at `d72b045b` passed the Rust/library/example and
preceding model-free controls, then stopped at watcher arming before any push.
The test observed a newly reserved empty JSON file before its armed record was
written. Production already polls a parsed armed record; the focused test repair
uses that same handshake at both startup sites. Seventeen native controls pass,
including bounded empty/partial-record refusal and completed-record acceptance.
The existing five-second arm, 15-second fixture and cleanup limits are unchanged.
No production runtime or model path changed. This adds the already routed
watcher test to the scoped delivery; the fresh guarded gate must pass before
publication. Original failure evidence remains retained with the run.

The registered proof run is
`D:/Compact_Evidence/candle/runs/root-lock-security-20261025-c24a6353/`:
`work-start.json`, `audit-verified-execution.json`, `audit-verified.json`,
`native-gate.log` and `summary.json` retain exact source/command/runtime/exit
bindings and the incoming-document recovery patch. Existing Candle target
cache remains under its owner; no bulk cleanup or other-repository edit occurred.

## 2026-10-25 - GenEye ZIP-only backport and finite package qualification

The owner-authorized Candle ZIP-only source commit
`81e1aa282922110569176464f86f54640b8daed5`, sole parent
`3fa7075e536e66b024d14cee3f6f423d81d67162`, changes exactly Cargo.toml,
Cargo.lock, npy.rs, pickle.rs and archive_tests.rs. Published integration
`f1b002c3733da283c57aebddd317346f5751330b` preserves the preceding main tree.
The guarded locked/offline native gate passed 585 Rust tests (14 ignored) and
197 release assertions on each PowerShell host. Exact publication proof remains
in `D:/Compact_Evidence/candle/runs/geneye-zip-backport-20261024-27d9b8c1/publication.json`;
these are retained publication results, not new tests in this documentation task.

GenEye repinned its six-package worker graph and coherent admission contracts
to `81e1aa28`. Its separately published clean build source is
`3200310fba0d0c81ed9fd5ab8acff0e78c0dffa1`. The corrected sealed CPU/CUDA
packages and private inventories retain their exact model/DLL inputs. Review
closed the stale-admission defect in a replacement controller, then corrected
the replay journal/owner locators in a fresh immutable packet. Its 37 model-free
tests and guarded seven-module/one-recipe import audit with five negatives
passed before execution; superseded packets remain unchanged.

The owner then authorized one attempt for 33,563-byte packet SHA-256
`caa0c31121d2a8a5d49e30aad7be5ef59ee95034c79e3ecd6b53ec39620c7d1f`.
Fresh admission passed with no competing workloads; receipt age at consumption
was 2.898039 seconds. The Windows Node controller exited 0 after 57,074 ms.
CPU t01/i01 and cleanup preceded CUDA t01/i01. Work was two loads, four requests,
twelve language forwards, two vision forwards, 3,470 input tokens and zero
output tokens/retries. Independent same-device numerical replay had maximum
answer delta zero. Ordering, native Q8 dispatch, shared Q8Rows storage and
all five owned process releases passed, with no owned listener remaining.

The allowance is consumed and closed. All eight original criteria, frozen
inputs and twelve intake owner files were preserved. The exact closeout is
[summary.json](D:/Compact_Evidence/GenEye/runs/d1-corrected-packages-3200310f-20261025-cfbcd3fc/attempt-caa0c311/summary.json),
SHA-256 `0e943fe6324b41a6fd4d62c775b56f9d3297afef44742bfa74142e6485fe28fe`;
its terminal is SHA-256 `bc404b2caaa486f20c916b14d2ee74b5f21b7a19bf2cb07dc29c5e96bf8cc7cf`.
This establishes the finite private q8 d1 cohort. Ordinary CUDA VLM retains
its dense policy and still needs separate qualification. Image accuracy/calibration,
caller usefulness, full LTS, installation and activation are not established
by four requests.

Read-only Review/Recheck then selected an eight-document Candle cleanup:
current source/pin/proof statements are reconciled, retained October 11/12
records are explicitly historical, and completed finite work leaves TODO.
Current main's lock matches the retained audited input and still has eight
non-ZIP findings at RustSec DB `21d909e4`; root-lock security closure becomes
the next Candle-owned batch. GenEye's remaining release evidence stays with
GenEye. Runtime/dependency/route/release bytes remain unchanged. Builds,
further model runs, installation, activation, commit and push are held.

## 2026-10-14 - MVP maintenance closeout

The owner selected Closeout + Publish for the reviewed nine-file maintenance
repair, retaining the existing 0.2.0 tag and all hosted assets. The writer now
hashes, parses and reports one admitted expectations snapshot; deterministic
before-parse/during-archive mutation and canonical CRLF controls pass 197
assertions per PowerShell host. Registry/current records and the bounded
archived Summary Bank lookup agree with the independent source-release boundary.

Review proof and the preserved context-budget failure/recovery remain under
`artifacts/releases/mvp-0.2.0-review-9a7c65c2-20261014/`. The local nine-file
closeout is 8,717 bytes, SHA-256
`857ec47640377e02ca0a812ab2c9742324cae16160650b0b63f70f22a7c2360c`.
Code/test/freeze/registry/routes match that proof; only current STATUS/TODO and
this closeout record are polished before the checkpoint. The clean committed
candidate must pass the guarded helper's native gate. Its exact source/tree,
observed remote main and unchanged release identities are retained externally
in `publish-20261014/receipt.json`; this source entry does not assert a future
publication result. No tag, asset, model or consumer operation is selected.

AI-edited: 2026-10-14 | agent=Codex/root | model=unknown | effort=unknown | task=overlay-mvp-maintenance-publish | change=closed nine-file maintenance and bound guarded delivery evidence

## 2026-10-14 - Overlay MVP publication and review

The independent five-overlay source MVP is published as
[`candle-overlays-mvp-0.2.0`](https://github.com/Shoozes/candle/releases/tag/candle-overlays-mvp-0.2.0)
at `9a7c65c2ebca67e7997ae1a73b652e38d0a3781f`, tree
`dc253834a70de59802401a498544c4618024e386`, annotated tag object
`fea29695c6bde8f1cf7b0654c5136c68bc103370`. Main/remote agree at publication;
the pinned upstream is zero behind/130 fork commits ahead. Historical
`lfm2-vl-mvp-0.1.0` object `7de0b4dc5f914e9b1d317da7f76f677d9f32b844`
and target remain unchanged.

The guarded native gate passed with 189 release assertions on each PowerShell
host. The source ZIP has 1,449 tracked files matching their committed bytes;
its 8,364,171 bytes hash to
`e49666846ff4817754e497b4aac4eac822a081bec46c4435fd3a40d25284de73`.
All four uploaded assets were read back and hashed before and after publication;
all 16 recorded owner PIDs were absent. A draft lookup through the published-tag
REST endpoint returned 404; the same draft was found by ID and verified before
publication, without recreating tags/releases or reuploading assets. Original
failure and raw task-return metadata remain retained; the compact index uses
the four explicit verified asset records.

The final external `publication-9a7c65c2/publication-closeout.json` under
`C:\DevStuff\candle-release-evidence\candle-overlays-mvp-0.2.0-20261014\` is
7,769 bytes, SHA-256
`f3b0f6a8f87fe9a08daf5da6d281bbc84c307b464e2dae071f8c5e6fc1810b82`.
It links original required receipts; it does not create new numerical claims.
The optional WSL Rust replay lacks cached `accelerate-src`; no fetch occurred.

Post-release Review/Recheck confirms remote source/tag/asset digests and the
prior checkout, inventory, archive and cleanup fixes. A new expectation-file
race was reproduced against the old writer, then repaired by hashing, parsing
and reporting one text snapshot. Both PowerShell hosts pass 197 assertions,
including edits before parse and during archive creation plus canonical CRLF
handling. Live routing/status/TODO and the superseded registry note are corrected.
The current freeze changes only the registry input hash; immutable `9a7c65c2`
and its reviewed digest remain the 0.2.0 release authority. Current local
verification is retained under `artifacts/releases/mvp-0.2.0-review-9a7c65c2-20261014/`.
The first native pass reached a 259 KiB archived HISTORY route and stopped at
the 256 KiB cap. Its failed proof is retained. The stable archived alias now
loads the route map and points to opt-in historical sections; no history or
acceptance is removed and no context ceiling is raised.
No new model work, downloads, consumer changes, commits or publication are part
of this review/repair. Deferred acceptance and closed allowances are unchanged.

AI-edited: 2026-10-14 | agent=Codex/root | model=unknown | effort=unknown | task=overlay-mvp-review | change=recorded immutable publication and bounded snapshot-race repair

## 2026-10-14 - Independent MVP scope freeze

The owner selected three independently finishable MVPs: Candle overlay source
0.2.0, Edge Windows core-runtime 0.2.1 at its existing Candle pin, and Symbio
engine-manager 0.1.1 on Codex 0.154.0. Experimental GPT-OSS work no longer gates
any release. Original acceptance and sealed receipts are unchanged.

Completed status narratives and the prior backlog remain recoverable at
[`63f0d2cd` LFM status](https://github.com/Shoozes/candle/blob/63f0d2cd275e4653b268939b429cbb9af25aba1a/docs/lfm2-vl/STATUS.md),
[GPT status](https://github.com/Shoozes/candle/blob/63f0d2cd275e4653b268939b429cbb9af25aba1a/docs/gpt-oss/STATUS.md),
and [prior TODO](https://github.com/Shoozes/candle/blob/63f0d2cd275e4653b268939b429cbb9af25aba1a/docs/lfm2-vl/TODO.md).
The final short GPT qualification is execution source `2adfa4a3`, delivered by
`a656f040` and reviewed at `63f0d2cd`; the native publication gate passed with
process-local `RUST_TEST_THREADS=2` after a parallel doctest linker OOM.

The unshipped August two-overlay release candidate is superseded explicitly by
the current five-overlay contract. Its old 156/20/167/13 expectations and
`6f74e7c` base are historical, not current release inputs. The historical
`lfm2-vl-mvp-0.1.0` annotated object and target remain immutable.

The old GPT-OSS Task 4 split-MMProj entry was a multimodal carryover, not an
accepted GPT text-model requirement. It is withdrawn from the execution queue;
the prior TODO above preserves its exact wording. No MMProj implementation is
requested for GPT-OSS.

Unpublished model-free practical Short preparation was parked byte-for-byte
under `artifacts/gpt-oss/practical-short-63f0d2cd-20261014/parked-source/` with
`parking.json`. Its draft packet `34ce68aa…dccc186` is unexecutable and fresh GPU
admission refuses 23,101,873,408 bytes against 20e9. Preparation Jobs released;
zero model payloads read, loads, forwards or outputs. It is not release source,
model qualification or a future execution allowance.

Current release-tooling proof: the native maintained gate passes, including
188 release-contract assertions on each PowerShell host and 461 GPT model-free
controls. Diffusion rollback integration and the LFM/diffusion/GPT manifests
also pass. WSL overlay replay passes; offline Rust replay cannot resolve cached
`accelerate-src`. The compact local source-bound closeout is retained in
`artifacts/releases/mvp-0.2.0-20261014/`. Source checkpoint/package/publication
remain separately authorized; no model work or consumer activation occurred.

AI-edited: 2026-10-14 | agent=Codex/root | model=unknown | effort=unknown | task=overlay-mvp-release | change=recorded scope freeze and native release-tooling proof

## 2026-10-14 - GPT-OSS review and prefill

Prior admission/owner fixes rechecked at `0994bfe4`; relative-path coverage and
published-state wording repaired. Model-free output-head work and remaining
production gates: [PROFILING](../gpt-oss/PROFILING.md#model-free-attribution-at-0994bfe4-2026-10-14).

## 2026-10-14 - GPT-OSS 8k

[Bounded proof](../gpt-oss/CAPACITY.md); 32k/routes held.

## 2026-10-13 - GPT-OSS memory

[Proof/prep](../gpt-oss/CAPACITY.md); 32k held.

## 2026-10-11 - d1 cancellation

Trace/post-sync vision cancellation stops pending work; CPU/CUDA counts and
recovery pass. Guarded closeout and source-bound proof: [STATUS](STATUS.md).

## 2026-10-11 - published d1 review and consumer delta recheck

Read-only Review/Recheck starts at published native/remote `main`
`ff81aabbc8c752aab2801a7a8602804de1c1ca87`, tree
`92ff2def63d6e23ed1a563525f8d2e6e816dc5c9`. Nine source hashes/Git blobs and
publication logs match. Session counts, partial failures/cache release, Q8Rows
fixtures, prompt/readout and example completion were inspected. Prior accounting,
loading/output and lint findings stay closed; no new runtime defect is found.

GenEye matches eighteen of nineteen approved source bindings. Its changed
`source/crates/geneye-core/src/process.rs` has approved
SHA-256 `11c19e2739125c7b6f361ad7ebfa75f8486d4a1f0c96a0fd5cef7c5295ef334e`,
current SHA-256 `456da8a2f2cdced1ff2db5806841ad936eee45483140ddaa153cb2f284e5a490`.
Approved bytes equal the `f9683595` Git blob. New changes are Linux-only
descendant reaping. Frozen Windows consumer proof stays valid; GenEye owns
review and affected process checks before portable qualification.

Cleanup corrects publication/source wording in four documents; runtime, routes
and inventories stay unchanged. Fresh offline CPU d1 tests pass 18/two ignores;
CUDA fixture/Clippy proof is reused at unchanged source. The new history entry
is condensed to preserve its route's 256 KiB limit. Detailed bindings, gate
results and local changes are in
`artifacts/lfm2-d1/20261011-published-recheck/verification.json`.
WSL's pinned dependency remains uncached. The owner selected four-document
Closeout + Publish; the saved identity is in
`artifacts/lfm2-d1/20261011-review-closeout/publication-receipt.json`
after helper success. No runtime/consumer edit, model call, download or bulk
deletion. Adapter/Edge and closed allowances retain their disposition.

## 2026-10-11 - d1 accounting and handoff closeout

The owner selected Closeout + Publish for the verified three-file d1
profiling-accounting repair and six consumer/current-state documents below.
Native `main` and freshly fetched `origin/main` both start at
`3fa7075e536e66b024d14cee3f6f423d81d67162`; the index is empty and the nine
named files are the entire task diff. All nine intake hashes match the preceding
review receipt. No additional runtime change is needed. Current records now
distinguish this authorized Candle publication from the completed local review
and GenEye's remaining portable handoff.

Closeout reuses authored CPU/CUDA regression and strict CUDA Clippy proof only
at the unchanged runtime hashes. The repair's native gate passes 529 Rust tests,
13 explicit ignores and six Python controls. Publication reruns the required
native formatting, locked/offline checks, tests, Clippy, Summary Bank, layout,
overlay and whitespace gate on the clean exact commit. Routes and inventories
are unchanged: LFM 208 paths (20 modified/188 added), union 281 paths/five
overlays/27 shared paths. All four prior owned verification PIDs are freshly
absent; referenced evidence, inputs and shared build caches remain retained.

Scoped forward commits preserve both histories. Exact saved source/tree,
remote equality, verification logs, owner release and the guarded helper
receipt are recorded in
`artifacts/lfm2-d1/20261011-accounting-closeout/publication-receipt.json`
only after helper success. No production-model requests, downloads, consumer
edits, PR, release tags or bulk deletion belong to this batch. WSL remains
unavailable because its pinned offline dependency is missing; the earlier CUDA
LIBCMT link warning is nonfatal. GenEye's proof retains Candle `3fa7075e`;
the real adapter/Edge and GenEye portable/LTS criteria remain incomplete in
their original owning tasks.

## 2026-10-11 - d1 review, recheck and consumer handoff cleanup

The review starts from clean native `main` at published Candle
`3fa7075e536e66b024d14cee3f6f423d81d67162`, tree
`4df52f11cbe493a84a4e279ca128878c3e916fbb`. Relative to numerical source
`7c9067bc`, only the five parity-closeout documents differ. Coverage includes
d1 Q8Rows header/row/storage admission, local loader propagation, session limits,
prompt/readout, independent-prefill cache reset and failure counts, native CPU
Q8 scheduling and CPU selector restoration, plus exclusive example traces and
completion-after-recheck. Other overlay boundaries were reviewed through their
registry; this is not a new numerical audit of unrelated models.

Previous loading/output/consumer findings remain verified closed. GenEye's
nineteen bound source files still match its approved packet; the consumer,
closeout, journal and consumed-marker hashes match their retained identities.
The source remains an unpublished working-tree candidate on GenEye
`f9683595382a1c4b4929448e535e1e620ec1747a`, with worker, all six resolved Candle
packages and packaging policy pinned to `3fa7075e`. New documentation findings
were a stale completed loading-assessment next task and a consumer handoff still
described as pending. Cleanup reconciles six existing documents and bounds the
remaining GenEye-owned portable gate in TODO. Routes and overlay path inventories
do not change. No consumer source edits, staging, commits or publication.

The final failure-path check reproduced one runtime accounting defect: the
profiled image path incremented its vision counter before synchronization,
reporting a forward that never started when synchronization failed. A scoped,
thread-local test-only synchronization fault reproduces the public failure:
all input/output/language work and native dispatch are zero, but the old vision
count is one. Moving that increment into the measured encode closure corrects
the counter without changing successful model execution. CPU and optional CUDA
regressions pass with zero work/answers, all questions unattempted, and exact
recovery on the same session. The fixture executes no production model. Focused
CPU d1 tests pass 18 with two retained-evidence ignores; the CUDA-enabled d1
suite passes 22 with the same two ignores, including Q8Rows parity. Both
8-GiB/600-second authored CUDA Jobs exit zero and release their PIDs.

Warnings-denied CUDA library/test Clippy initially exposes two pre-existing
single-image clones in the neighboring CUDA test. Replacing those clones with
borrowed singleton slices closes both lints; strict Clippy and rebuilt CUDA
fixtures pass. The first CUDA caller check read an unsupported `exit_code`
receipt property and reported a false failure after 22 passing tests. Validation
of the original `child_exit_code: 0` and process-release fields corrected that
caller error without rerunning that completed Job. The second Job qualifies the
later test-only lint repair. Original receipts and failure logs remain intact.

The earlier human-approved consumer run uses two loads/four requests, twelve
language/two vision forwards, zero output tokens, warmup or retries, CPU before
CUDA. All 52 numeric answer values match their same-device producer exactly.
Native counts are 501/638 for text/image on each device; typed and lexical key
order, shared 278,528,000-byte Q8Rows storage and zero additional lookup bytes
pass. Both owner/worker families exit with complete cleanup and no listeners.
Image case i01 still selects `diff`; numerical parity establishes no accuracy
gain. Its general owner ceilings are 22 requests/3,600,000 ms, while the frozen
qualifier supplies the tighter four-request cap and 900,000-ms per-device abort.

Retained evidence root: `D:\GenEye-evidence\candle-q8rows-adoption-20261010`.

- `consumer-verification.json`: 12,716 bytes, SHA-256
  `a68f91ed3e8d5a5f8666903df1a317520178b2c59876dc7243ff2cea07e2cdc7`.
- `closeout.json`: 11,705 bytes, SHA-256
  `4d2f1f995ab5cb1809bca032e81d3e0ad0d73839093260fb744e2a6d6b4f5d7e`.
- `consumer-proof-20261010/proof.jsonl`: 30,461 bytes, SHA-256
  `af7165d179b978ed754e00edc85c415881bf5eecdd072a39af6753d34c09e349`.
- `allowance-consumed.json`: 321 bytes, SHA-256
  `da680918add715c75bde6524c22f2bd8cbbc6f77ac4d97fae4e2a695011bd5c5`.

These are reused immutable consumer receipts, not new inference in this review.
GenEye's source gate records 1,642 Rust passes/10 ignores and 543 Node passes/
two skips, with focused offline WSL checks; that evidence keeps its own source.
Portable packaging still requires separately authorized publication and a clean
published candidate. Installed LTS, frozen qualification and unrelated owner
work remain outside this Candle documentation cleanup. Original Candle model
proof retains `7c9067bc`; no closed allowance is reopened.

Current-task baseline: the read-only native Summary Bank verifier and initial
native gate pass. The new regression fails on the prior counter placement with
Cargo exit 101 (`vision_forwards: 1` instead of zero); its log is retained as
`regression-before.log`. Final `pwsh -NoProfile -File
.tools/verify-before-push.ps1` passes 529 Rust tests, 13 explicit ignores and six
Python controls, with formatting, locked/offline library/four-example checks,
strict CPU Clippy and route/layout/overlay gates. The focused command
`cargo test --locked --offline -j 2 -p candle-vlm --lib lfm2_d1` passes 18 tests
with two explicit retained-evidence ignores. The CUDA build uses
`cargo test --locked --offline -j 2 -p candle-vlm --lib --features cuda --no-run`;
its named executable runs filter `lfm2_d1::tests --test-threads=1` in the bounded
Job. CUDA library/test Clippy uses
`cargo clippy --locked --offline -j 2 -p candle-vlm --lib --tests --features cuda -- -D warnings`.

Current-task proof is `artifacts/lfm2-d1/20261011-review-recheck/verification.json`.
Code is frozen before the final native gate; only completion records change
after it, with final document/route/inventory/whitespace rechecks. At this local
review milestone all nine named files remained uncommitted. Routes and
inventories are unchanged: LFM 208
paths (20 modified/188 added), union 281/five overlays/27 shared paths.
A read-only check
confirms `accelerate-src` 0.3.2 is absent from Codex-Compat's Cargo cache and
source tree; the unchanged failing Cargo replay is not retried. New CUDA proof
is limited to authored fixtures; no production-model call or accuracy claim.

## 2026-10-10 - Q8Rows parity documentation closeout

The owner separately requested Closeout + Publish for the completed Q8Rows
parity records. Native `main` and freshly fetched `origin/main` start at
`7c9067bc494e1cc98bdd2a83151b056757897c1c`; the index is empty and only the
five task documentation files are modified. All 124 retained runtime/evidence
bindings and five original documentation bindings match at intake.

The loading contract now describes implemented behavior. Current status and
startup routes distinguish the completed inference batch from its authorized
documentation publication. The completed loading acceptance is moved out of
TODO; the real adapter/Edge gate and separate GenEye adoption retain their
owners and completion criteria. Summary Bank routes and overlay path counts
are unchanged; their validators remain required for this closeout.

`pwsh -NoProfile -File .tools/verify-before-push.ps1` passes 528 Rust tests,
13 explicit ignores and six Python controls, with format/check/Clippy and
route/layout/overlay gates green. The LFM manifest passes at 208 paths
(20 modified/188 added); the union remains 281 paths, five overlays and
27 shared paths. Logs are retained under the closeout root below. The guarded
helper repeats its mandatory native gate on the clean exact publication commit.

Immutable production proof is
`artifacts/lfm2-d1/20261010-loading/production-parity.json`, SHA-256
`35c1be0bb8abf5ff0a0a3e4f483a20ef4d80fa603f5e0b833cb37db74e46cf0c`.
The four parity PIDs are freshly absent and no d1 tensor staging remains.
Original inputs, traces, receipts, replay scripts and shared build caches are
deliberately retained for reproducibility. No new production forwards,
downloads, default changes, consumer edits or bulk cleanup.

Only named task files are staged. Candle's `.tools/gitpush.ps1 -Yes` verifies
the clean exact commit with the native locked/offline gate and publishes it
without force. Exact successful commit/tree/remote equality and useful gate
logs are retained in
`artifacts/lfm2-d1/20261010-q8rows-parity-closeout/publication-receipt.json`
only after helper success. The numerical source remains `7c9067bc`; the
documentation commit does not relabel or overwrite earlier proof. WSL's
uncached dependency and GenEye's separate pin/package/worker proof remain
the recorded limitations. No release tags or PR.

## 2026-10-10 - Fresh d1 Q8Rows production qualification

The owner approved the prepared eight-request allowance separately from guarded
progress publication. Execution uses the unchanged clean published source
`7c9067bc494e1cc98bdd2a83151b056757897c1c` and the retained five d1 inputs.
The release example rebuild passes locked/offline. Frozen `t01`/`i01` requests
run in DenseF32 and Q8Rows on CPU first; the successful CPU gate admits CUDA.
Each of the four native Jobs has a 16 GiB limit and 1,800-second deadline.

All twelve same-device logit comparisons and every typed answer are bit-exact
between modes. Six CPU/CUDA Q8Rows vectors have maximum absolute error
0.000011444091796875 against 0.02; projected-feature cosine is
0.999999999989375 against 0.9999. The pinned official renderer/tokenizer checks
all 24 prompts/alias groups, 12 text token sequences and 24 typed readouts.
Maximum independent readout error is 1.1102230246251565e-16 against 1e-6.
Native Q8/F32 dispatch, the retained 137 Q8/27 F16-source projector mix,
question/image work counts and tied token-table storage remain unchanged.

The allowance is consumed and closed: exactly eight requests, 24 language and
four vision forwards, zero output tokens and no retries. All four Jobs exit
zero and release their PIDs. Final retained-artifact, source/binary and staging
rechecks pass. Compact source/trace/command/resource proof:
`artifacts/lfm2-d1/20261010-loading/production-parity.json`. Earlier load/proof/
publication receipts remain immutable. This completes the selected loading
Done When gate; completed acceptance moves out of TODO. Current native formatting,
locked/offline crate checks and document/route/inventory checks accompany the
proof; the previously published full Rust/Clippy gate is reused at its identity.

No production code changes, model downloads, default changes, consumer edits, Git staging,
commits or publication. WSL's missing offline dependency remains unrun. This
two-case comparison is not a new 20-case quality study, independent full-model
oracle or inference-speed benchmark. GenEye owns adoption and pin/package/worker
proof under separate authorization. The remaining real-adapter gate retains its
producer prerequisites.

## 2026-10-10 - Guarded d1 progress closeout

The owner requested Closeout + Publish for the verified runner repairs and
optional Q8-row loading batch. Native Git owns the existing `main`; refreshed
`origin/main` was `ebf2f85e96d264c3d78f7f35b22da3cc0a9abcaf` at intake, with no
unrelated index entries or outgoing commits. Every runtime source binding and
all fourteen released Job receipts match the retained loading proof. Current
`cargo test --locked --offline -j 2 -p candle-examples --example lfm2-d1`
passes six controls. No new production inference or allowance consumption.

The output-integrity checkpoint is
`1601f971723422910b0b6d37bd2280d3b9e10f68`: exactly the source-bound original
repair in named staged files, including report completion after final recheck.
The subsequent forward commit owns optional row loading and current records.
Publication uses only `.tools/gitpush.ps1 -Yes`, which verifies the clean exact
commit/tree before its non-force push. The closeout's compact identity record is
`artifacts/lfm2-d1/20261010-loading-closeout/publication-receipt.json`, retained
only after helper success; it binds the helper log and prior local proof.

All task model/test Jobs and tensor staging are released. Proof, immutable
inputs and shared build caches are deliberately retained; no bulk deletion,
weights, consumer edits, release tags or PR. The larger loading qualification
remains open for the separate fresh eight-request parity allowance. Saving this
verified scoped progress does not qualify production mode adoption or imply a
CUDA/full-startup speedup. WSL's uncached dependency remains an unrun limitation.

## 2026-10-10 - Optional d1 Q8-row loading implementation and local proof

Dropin classified the prior runner-output findings as locally complete and
preserved those repairs. Work selected the first active loading item after
bounded retained-header inspection: d1 ties its Q8 token table to output, and
the default F32 lookup copy costs 1,000 MiB. Early full-model quant admission,
lazy vision and lower-bit artifacts remain independent candidates.

Additive model/hybrid/d1 constructors opt into retained Q8_0 rows; existing
constructors and options structs retain DenseF32 behavior. Lookup results stay
F32, with checked header/storage/IDs before payload or CUDA row dispatch and
explicit table/sharing accounting. The example adds `--text-embedding` and a
mutually exclusive, verified zero-forward `--load-only` path. Prompt/readout,
major Q8 linears, native projector mix, cache and decision accounting remain.

Twelve fresh-process retained-artifact loads and two authored CUDA test Jobs
exit zero and release their PIDs. Q8Rows removes the 1,048,576,000-byte F32
copy; median peak Job memory is 5,149,970,432 to 4,097,708,032 bytes on CPU
and 5,806,395,392 to 4,757,143,552 on CUDA. CPU constructor medians improve
2,874.851 to 2,671.690 ms; CUDA and full-Job timing ranges overlap. No cold-disk
or inference speedup is claimed. CPU/CUDA authored lookup/logit/readout/image/
failure/cache/count parity is bit-exact between modes. The final native gate
passes 528 Rust tests (13 ignores), six Python controls, formatting, locked/
offline checks, Clippy and route/layout/overlay gates. Strict CUDA Clippy and
the 208-path LFM manifest pass. Union: 281 paths, five overlays, 27 shared.

The new loader fixture initially lacked its tiny processor config; that
test-only setup repair passes the focused replay and final gate. WSL's pinned
offline dependency remains uncached and unrun. Proof:
`artifacts/lfm2-d1/20261010-loading/verification.json`, SHA-256
`04ae95b5473c32cd88c8ae3c21e67c2aa52f9d22feb9bfb0cc580b42440d2d47`.
The original measured snapshots and older production receipts remain immutable.
This records completed local implementation, not completed production
qualification. Zero new production forwards; the fresh eight-request allowance
is pending. No commit, push, consumer edits, downloads or owned bulk cleanup.

## 2026-10-10 - d1 example output-integrity review and repair

Started at clean published `ebf2f85e96d264c3d78f7f35b22da3cc0a9abcaf`;
the delta recheck found no changes since the previous review. Prior Noul and
typed-receipt fixes remain intact, and all eight CPU projection source bindings
still match their retained proof. Expanded review of the standalone runner found
two existing defects: its trace absence check preceded a replacing safetensors
writer, and its complete run report preceded the final artifact identity recheck.

Five authored regressions reproduced both defects (three pass/two fail, exit
101) before repair. Tensor serialization now streams to owned sibling staging,
syncs the file and uses an exclusive hard link; a competing destination remains
unchanged and staging is released on success/error. Report publication is gated
by the final retained-handle/path recheck. Exact safetensors bytes/layouts and JSON
schema/order remain. A filesystem without hard-link support fails explicitly.

`cargo test --locked --offline -j 2 -p candle-examples --example lfm2-d1`
passes all five controls. The maintained native verifier now executes them;
`pwsh -NoProfile -File .tools/verify-before-push.ps1` passes 520 Rust tests,
13 explicit ignores and six Python controls, with format/check/Clippy and
bank/layout/overlay gates green. Focused runner-output routing separates example
I/O from the reusable library group and expands the existing exclusive-publication
issue route. Current overlay inventories remain 204 LFM paths and 277 union paths.

Retained regression/gate logs: `artifacts/lfm2-d1/20261010-output-integrity/`.
Source/evidence receipt: `verification.json` in that root, SHA-256
`cd50360c67a4abe5bbde8e1859ceb15e70019c04ae2e1028dd0a3ce1b8c5c653`.
No production forwards, downloads, model math, loading modes, consumer changes,
Git staging, commits or publication occurred. Temporary test/staging files are released;
existing proof and shared build caches remain retained. WSL's unchanged offline
dependency gap is not repeated. Loading-mode selection remains the next TODO.

## 2026-10-09 - d1 post-publication review and recheck

Read-only review at published `3e08ad3201212b8da726ad15026f2a9b9071a39d`
confirmed all eight CPU projection source bindings and the guarded publication
and closeout digests. The paired synthetic 128000-column Q8/F32 component
improvement remains about 6.2 times with exact legacy kernel parity; no new
model forwards or end-to-end latency claim were added.

Rechecked the 2026-10-08 d1 cleanup findings: Noul true/false criteria are
unique before rendering, the typed receipt validator and six negative controls
remain intact, and current startup/status routing reflects the CPU proof and
the WSL offline dependency gap. No new defect was found in the completed CPU
projection path. The full-hybrid load, F32 embedding expansion and late text-Q8
admission remain the next scoped improvement in `TODO.md`.

No tests or model runs were repeated during this review. Cleanup touched only
`TODO.md`, `STATUS.md` and this history note; source, runtime evidence and the
published identity remain unchanged.

## 2026-10-09 - Native d1 CPU single-row projection speedup

Selected from the published `7425c84338f5185052995856a6652b2ab306332d`
checkpoint. The frozen authored profile established that one 128000-column
Q8/F32 vocabulary row uses one worker and costs about 23.6 ms regardless of
one/sixteen available workers. Large one-row calls now use disjoint 256-column
tasks with immutable Q8 storage/F32 inputs; small and single-worker calls keep
row scheduling, and multi-row calls retain four-row weight reuse. AVX row
counts are specialized without changing FMA/block/group/reduction order.

Two numerical-correct scheduling candidates regressed unchanged call shapes;
their diagnostics are retained. The qualified implementation preserves exact
legacy parity for nontrivial F32 values and improves the paired wide projection
from 23.2192 to 3.7279 ms, about 6.2 times, with non-overlapping ranges.
Selected multi-row cases improve and small/single-worker performance remains
essentially unchanged. These are component timings, not model/request latency.

Native gate: 515 Rust passes, 13 explicit ignores, six Python receipt-control
passes; strict maintained library Clippy and bounded CUDA regression pass.
Three focused CPU tests cover exact/scalar parity, boundaries, malformed inputs,
offsets/batches, unchanged Q8 bytes and dispatch counts. Retained readout replay
passes 120 vectors with error `2.4232748696562112e-8` under `1e-6`; all 162
input hashes remain unchanged. Five profiles, replay and CUDA regression use
bounded Jobs, all exited zero and released their PIDs. Profile peak stays below
286 MiB under 8 GiB. No new model calls, downloads, training or consumer changes.
The existing WSL offline cache gap remains a secondary unrun limitation.

Exact scope/commands/timings: `D1.md`. Source/evidence binding:
`artifacts/lfm2-d1/20261009-cpu-single-row/proof.json`, SHA-256
`6b211a591fe5f093402fa07c866b83ee0dfa9593f40722aad67bfb89e1173fbf`.
The final commit's successful guarded publication is bound by
`publication-receipt.json` in that root after helper success and remote equality.
Current union: 277 paths, five overlays, 27 shared; LFM inventory: 204/20/184.
Optional loading modes are the next independently scoped Candle task.

## 2026-10-09 - Pinned upstream and CPU quantized execution options

Preserved published `f93a4111ae41683b548758225940f80de6cd37e8` and integrated
official `c68b24997319b8d76e5a4e775dab197c7f26322a` through merge
`e445e88d8ff803c5889eedd895e7c689b2ad4115`. Implementation commit
`34830c195df9143fe1c997d7682fc4e0cd5bdc93` adds synchronous scoped
Auto/GenericTiled/GenericRowwise CPU execution, checked generic buffer/scratch
boundaries and pre-load quantized-LFM2 example validation. Native d1 Q8/F32,
Qwen rounding, optimized Auto repacks, ug/onig, model defaults and dependency
pins remain. Normalization now matches upstream and its overlay entry is removed.

Native gate: 512 Rust passes, 12 explicit ignores and 6 Python passes.
Focused normalization/CLI/scope tests, strict CPU/CUDA Clippy and ug check pass.
Bounded CUDA proof: 5 option tests, 3 native Q8 tests and 7 ug/custom-op tests
pass; all Job PIDs were absent after cleanup. The overlay regression's stale
four-overlay fixture was repaired, then all 12 checks passed. Current union:
276 paths, 5 overlays, 27 shared; LFM inventory remains 203/20/183.

Frozen authored release timings show tiled prefill 1.10–1.33 times faster than
row-wise for the selected Q4K/Q8 shapes on Ryzen 9 7950X; single-row timings
are essentially unchanged. These 636 synthetic matrix operations do not
measure d1's native path or real-model latency. WSL offline replay is unavailable
because its cache lacks accelerate-src; CUDA links retain the nonfatal LIBCMT
warning. No downloads, new model inference, consumer changes or tags occurred.

Exact commands, timings and limits are in `UPSTREAM_SYNC.md`. Retained source
and evidence binding: `artifacts/upstream-sync-20261009-cpu-options/proof.json`,
SHA-256 `b4c7c1d46e5003c719d465f37a53dbe6196182fbcbe482fea1553e57cb6c8e3e`.
The final closeout commit's successful guarded publication identity is owned by
`artifacts/upstream-sync-20261009-cpu-options/publication-receipt.json`; this
file is retained only after helper success and remote/main equality.

## 2026-10-08 - GenUni and Edge diagnostic preparation

Preparation used native `main` `237a01d66c8048a81292840a09bdd5fef76e7532`.
GenUni found no retained trained 2.6B adapter or selected training/held-out
plan in the inspected producer roots. Cached Q8 and native HF files are base
inputs; native execution, conversion lineage and adapter quality remain
unqualified. Producer findings and base identities are retained in
`artifacts/adapter-coordination/20261007-c74b9fea/coordination.json`.

GenUni prepared four Candle Rust cases with eight numbered/unnumbered views.
Candle verified source pins and outcomes in that directory's
`source-outcome-review.json`. The reviewer authored the original repair;
these are exposed development controls, with no independent unseen or
model-choice claim. The existing six-case Python catalog remains separate.
The proposal-specific manual rubric and scorer proof are retained in
`artifacts/adapter-coordination/20261008-edge-a9234115/handoff.json` and its
referenced GenUni leaf. Its prior Windows and WSL2 `Codex-Compat` proof passes
32 manual-scorer and 17 association tests per lane. Process and request
creation clocks are distinct; requests have a 30-second deadline.

Edge's frozen export preserves production rails, empty-think prefill,
top-k 50 and repetition penalty 1.05 over 64 tokens. Candle verified 326
bindings, including 309 source files and the CPU API. Three original
512-output views exceed context 2048. The retained `policy-decision.json`
selects a uniform 384 reserve: all eight fit, maximum total 1998, with
unchanged prompt/token-ID hashes. The original proposal/export is preserved.

The pending CPU packet is Edge's
`runtime-data/proofs/stock-q8-candle-invocation-20261008-01/`, manifest
SHA-256 `82e54ffd5696f96adfc7b55f5582a8b395ca162e250225a100c206fbf5cb9f47`.
Its ten offline collector tests and Candle's model-free preparation pass;
330 pins cover all eight views. Original 48-GiB physical/100-GiB D-free
floors failed observation. The separate CPU/C-output proposal uses 8/1-GiB
server/client Jobs, 32/16-GiB physical preflight/reserve, 40/8-GiB commit
preflight/live floor, 25-GiB C free and 64-MiB outputs; D remains read-only.
Execution approval was absent and no old exception transferred.

Original protocol/native verification is retained in
`artifacts/adapter-coordination/20261008-edge-a9234115/`; the thirteen retained-file
controls and subsequent first-read regression are preserved in
`20261008-cleanup-c1/` and `20261008-config-bound-c2/`. The four-document snapshot
published at 4f2a068e is recorded in `20261008-publication-p1/`.

The admitted owner batch then stopped at its first capabilities check: the HF
snapshot symlink failed Edge's regular-file admission, and repeated retirement
collided with exclusive cleanup-copy creation. One API session existed; no
model request/call occurred and seven views remained unattempted. Import and
exact scorer replay retained all eight unbound. Original failed receipts,
independent PID/port observations and the Edge-owned next boundary are retained
in `artifacts/adapter-coordination/20261008-stock-diagnostic-w1/`. No quality or
adapter acceptance follows, and the consumed approval/run cannot be reused.
GenUni's read-only recheck confirmed both defects and the eight-slot disposition.
The subsequent three-document closeout proof is retained in `20261008-publication-p2/`.

## 2026-10-07 - Quantized LFM2 F32 LoRA admission closeout

Scoped local repair at native main baseline
b274902312a39cbe1b0028141276f43e64b56096. The public replacement path now
validates `alpha/rank` in F32 before changing the active adapter or caches.
It retains the existing F64 execution coefficient and rejects conversion
overflow/underflow. No clamp, dependency, kernel, model format, or consumer
change was introduced; D-0070 records the admission decision.

- The starting release `lfm2_lora` filter passed two tests. Adding the new
  cases reproduced both failures on the former implementation (Cargo 101:
  three passed, two failed). After repair, all five LoRA tests pass, including
  preserved identity/generation, masks, both caches, and exact next-token
  continuation after rejection. F32 maximum and smallest positive subnormal
  admission are covered. The release `lfm2` filter passes all 46 neighbors.
- Commands: `cargo test --locked --offline --release -p candle-transformers --lib lfm2_lora`
  and `cargo test --locked --offline --release -p candle-transformers --lib lfm2`.
  The focused release source index precedes a formatting-only assertion repair;
  the maintained debug gate binds the final formatted source hashes.
- Native CPU checks pass: `cargo fmt --all -- --check`;
  `cargo check --locked --offline -p candle-core -p candle-nn -p candle-transformers -p candle-vlm`;
  `cargo check --locked --offline -p candle-examples --example lfm2 --example quantized-lfm2 --example lfm2-vl`;
  `cargo clippy --locked --offline -p candle-transformers --lib -- -D warnings`.
- `cargo test --locked --offline -j 2 -p candle-core -p candle-transformers -p candle-vlm`
  passes the full maintained CPU suite, including 146 transformer library
  tests (five existing external-model ignores), five generation and eight
  NMS tests, 37 VLM tests, and 45 core doctests (one existing ignore).
  `cargo test --locked --offline -j 2 -p candle-examples --example lfm2-vl`
  passes all 33 example tests.
- The initial maintained run failed in 44 core doctests with E0460/E0462
  dependency-loading errors when the 8 GiB job reached 8,760,901,632 bytes.
  The narrow `cargo test --locked --offline -p candle-core --doc tensor::Tensor::full`
  and complete retry both passed with process-local `RUST_TEST_THREADS=2`;
  the full retry peaked at 1,399,197,696 bytes. No cache deletion or core/pin
  repair was needed. The failed receipt/log are retained.
- PowerShell 7, Rust/Cargo 1.97.1, native MSVC, locked/offline Cargo, two build
  jobs, the existing D: target/temp, and 900-second/8-GiB Job Object bounds
  were used. All eleven launched Cargo roots were absent after teardown.
  Proof lives in `artifacts/lfm2-lora-scale/20261007-d56162f4/verification-summary.json`
  (SHA-256 5d94423b97fda9e577bb5d6b99fe6d6ebfc5b93838460e20d63ccc45b932cbcc)
  with source indexes and sealed receipt/log hashes. Retain the evidence and
  owner-managed build cache; no service or endpoint was launched.
- Native `pwsh -NoProfile -File scripts/lfm2-vl/verify-summary-bank.ps1`,
  `python scripts/lfm2-vl/verify-module-layout.py`, both GPT/LFM mod-manifest
  scripts, `bash scripts/verify-fork-overlays.sh` (236 paths, five overlays,
  24 shared paths, ten task paths), whitespace, and local links/anchors pass.
  Existing routes and path inventories remain unchanged.
- Metadata-only inspection of the operator-supplied `D:\huggingface-cache`
  found base snapshots, including LiquidAI/LFM2.5-2.6B-GGUF revision
  84022ce711b28455e8c4fc364ce68c00cf995875, and no retained adapter/training/
  held-out metadata in those snapshots. GenUni's inputs and Edge qualification
  remain required by the unchanged active Done When contract. No production
  weights, downloads, CUDA inference, or consumer repinning belongs to this
  local prerequisite.
- The owner authorized closeout and scoped publication through Candle's
  guarded `.tools/gitpush.ps1 -Yes`. Its fresh clean-commit native gate and
  exact remote identity belong to `artifacts/publication/last-push.json`.
  The prior b2749023 publication receipt is preserved at
  `artifacts/lfm2-lora-scale/20261007-d56162f4/prior-publication.json`.

## 2026-10-07 - GPT-OSS evidence and handoff cleanup

Documentation-only review, recheck, and cleanup at local main
b274902312a39cbe1b0028141276f43e64b56096 plus the existing unpublished research
note. GenAce MVP/LTS and GenUni's foundation retain priority.

- Review followed Summary Bank routes for current handoff/overlay ownership,
  GPT-OSS packed CUDA and diagnostic seams, and dense/quantized LFM2 cache
  behavior, tests, and composite consumers. This was the selected current
  batch, not a fresh runtime qualification of every inherited architecture.
- Recheck confirmed the three prior LFM cache findings remain closed: current
  source hashes, all nine receipt/log pairs, and the verification-summary seal
  match the prior gate. Summary SHA-256 remains
  f29bfb6cd565d6d75a015f47c46a946b296ca280bf68a45b0bd2cb4c42f8c4b3.
  This pass inspected retained proof; it did not rerun those tests.
- The external GPT-OSS short-parity receipt remains a passed uncommitted
  candidate at tree 69830f1d244ef0d13b734ee48d5bf7243366c371.
  The accepted performance packet still hashes to
  616b188eadb04b27f7834a952d45a7cfd8ec9ff8a0b68413ce8a5aa468a71431,
  with executed source 4a4699981ed55bb11e857c58923c67133559145d,
  8/512/2048 prompt tokens plus 32 generated, and physical GPU peak
  19,723,714,560 bytes within the existing 20,000,000,000-byte ceiling.
- Cleanup reconciled stale synthetic-only/no-inference wording in the GPT-OSS
  module documentation, STATUS, SOURCES, and MOD_MANIFEST. It separates assembly,
  component fixtures, external short parity, and bounded performance from
  maintained product/default and cross-device qualification.
- LFM status now distinguishes the published cache batch and its resolved
  publication receipt from this documentation candidate. Completed GPT-OSS
  Tasks 2/3 were moved below verbatim; their old present-tense statements are
  historical. Active Task 4 and the real immutable adapter gate were preserved.
- Files: candle-transformers/src/models/gpt_oss/mod.rs documentation header;
  docs/gpt-oss/STATUS.md, SOURCES.md, MOD_MANIFEST.md; and
  docs/lfm2-vl/STATUS.md, TODO.md, HISTORY.md. No executable logic, kernel,
  dependency pin, model input, source-reference pin, or receipt was changed.
  No build, model/CUDA run, download, installation, commit, or publication
  belongs to this slice. Native format, Summary Bank, GPT/LFM manifests,
  overlay union, whitespace, local links/anchors, seven-file scope, unchanged
  executable Rust, verbatim archive, and unchanged Task 4 checks passed.
  The first sandboxed format check returned OS error 5; its approved retry
  passed. Git Bash used explicit PATH and process-local safe.directory.
  The initial archive fragment was corrected before its successful recheck.
- Hunk ownership: GPT-OSS owns its module/evidence wording; LFM2-VL owns the
  project handoff, backlog, and history organization. Existing shared-path
  registration and publication inventories remain unchanged.

### Archived completed GPT-OSS backlog contracts

The following records retain the wording and gates from their original
completion checkpoints; use GPT-OSS STATUS for the later evidence boundary.

### [x] GPT-OSS Task 2: independent GGUF numerical and resource proof

- What: Add independent numerical fixtures for the hash-pinned GPT-OSS GGUF
  admission boundary, plus explicit token/cache byte bounds,
  cancellation/rollback, and no-duplicate/load-leak evidence.
- Why: Task 1 proves exact directory admission and tensor ownership but does
  not prove runtime numerical behavior or bounded resource ownership.
- When: Only after the Task 1 source and delivery commits are accepted; before
  any packed CUDA executor or exact-model parity claim.
- Where: `candle-transformers/src/models/gpt_oss/`, focused fixtures/tests,
  `docs/gpt-oss/STATUS.md`, and the owned verification records. Keep the
  selected production artifact external and do not add downloads or weights.
- How: Use reference values generated independently of the implementation
  under test, exercise bounded token/cache paths and cancellation rollback,
  and record exact counts, byte ceilings, identities, and cleanup results.
- Done when: Independent component values, resource bounds, rollback, and
  duplicate/load-leak checks pass on native CPU with no Q8/default behavior
  change; CUDA remains unopened until this gate is green. **Complete:** the
  digest-pinned synthetic oracle and all resource/rollback/ownership checks
  pass in the 27-test focused GPT-OSS run.
- Verification: Focused GPT-OSS tests, locked native transformer checks,
  summary-bank and overlay verifiers, `cargo fmt --all -- --check`,
  `git diff --check`, and the full guarded publication gate.

### [x] GPT-OSS Task 3: packed CUDA executor

- What: Design and implement a packed CUDA executor for the admitted GPT-OSS
  GGUF representation without silently densifying the major MXFP4 weights.
- Why: CUDA work is ordered behind the independent CPU numerical and resource
  proof and must not hide model, cache, or ownership defects.
- When: Only after Task 2 is accepted and the owner authorizes this separate
  gate; exact-product numerical parity remains separately gated from the
  bounded assembly proof.
- Where: `candle-transformers/src/models/gpt_oss/`, CUDA-gated kernels/tests,
  and the GPT-OSS proof records. Do not change Edge/Harmony integration or the
  maintained Q8 default.
- How: Preserve the admitted tensor identity, prove packed-resident ownership,
  match the independent CPU oracle on the available CUDA lane, and publish
  explicit device memory, cancellation, rollback, and cleanup evidence.
- Done when: CPU parity remains green, the packed CUDA path is opt-in and
  feature-gated, no dense fallback is hidden, resource/cleanup receipts pass,
  and production claims remain excluded without a numerical/tokenizer
  inference receipt.
  **Complete:** the native RTX 4090 lane passed direct packed-kernel,
  attention/router component, uncached/cached forward, exact cache admission,
  cancellation rollback, eviction/retry, typed failure, and pre-device static
  budget checks at the pinned oracle tolerance.
- Corrective follow-up in the current checkpointed slice is complete: the
  expert helper's pure contribution contract is explicit, the zero-expert
  post-MoE residual is asserted directly, an independently generated
  two-layer CPU/reference/CUDA trace covers sliding/full attention, sinks,
  unequal routing, and nontrivial positions, and packed CUDA narrowed views
  match their materialized-copy path with launch guards.
- The same bounded slice now assembles fused and converter-style split
  synthetic GGUF fixtures, then the exact owner-selected artifact, through one
  retained load session. It now normalizes the GGML MXFP4 wire layout before
  execution, denies Windows write/delete sharing, keeps the identity-verified
  handle through loading, and binds the registry lease to the live model/runtime
  owner. CUDA validates all public config fields and commits staged cache state
  only after synchronization, finite-output, and final-cancellation checks.
  It proves `GptOssWeights` construction and registry cleanup without copying
  model bytes into the repository; tokenizer, forward-logit, and production
  parity remain deferred.
- Current verification: the focused CPU run passed `37/37` with one ignored
  exact-artifact test; the CUDA run passed `45/45` with one ignored test; the
  owner-selected external-artifact assembly test passed in `613.20s`.
- Short exact-parity follow-up is complete for its bounded CUDA gate: the
  hash-bound runner matched all 20 tokenizer IDs, loaded the exact external
  GGUF, constructed CUDA state, verified cancellation rollback, and passed
  prefill/decode under exact top-1, top-k, mean, and total-variation criteria.
  It also passed deterministic reset/replay and registry teardown. The raw
  prefill full-row maximum `0.4869547` is retained as a clipped-tail
  diagnostic; it does not fail the separately bounded criteria. The success
  receipt is `artifacts/gpt-oss/short-parity/receipt.json`.
- Verification: CPU focused/full gates first, then the authorized CUDA build,
  numerical comparison, memory/cleanup receipt, summary-bank and overlay
  verifiers, and guarded publication.
  Performance follow-up: the bounded harness now defaults to optimized
  release, records exact build/model/tokenizer/GPU/runtime identities, enforces
  the exact 20,000,000,000-byte Edge ceiling with fail-closed observed-device
  monitoring, refuses targets above 8192 total tokens, records checked
  static+KV+workspace accounting, and preserves cancellation, stop reason,
  incremental evidence, and cleanup attribution. Its model-free qualification
  suite passes 16 tests. The accepted owner packet passes 8/512/2048 prompt
  cases with a 32-token reserve at
  `artifacts/gpt-oss/performance/bounded-release-packet-safe.json`. The clean
  8160-prompt diagnostic is retained but superseded after a physical-ceiling
  sample; the former 32k-matrix timeout remains historical, and no 16k/32k
  optimization claim is made.

## 2026-10-07 - LFM2 cached forwarding review, repair, and recheck

Complete on native Windows/MSVC Rust 1.97.1, PowerShell 7.6.6, local `main`
at `ee1139b15b9364676ae208ab3ccd24437666d87a` plus the named working-tree
changes. The starting checkout was clean; review/repair stayed local. The owner
subsequently authorized closeout, a scoped commit, and guarded publication.

- Review used the current Summary Bank and selected source for dense/quantized
  LFM2, the LoRA hook, hybrid/composite consumers, Qwen admission/cache handoff,
  and local proof ownership. It did not requalify production models, CUDA,
  consumer applications, or unrelated inherited architectures.
- Rechecked defects: both short-convolution paths ignored cached inputs when
  a continuation contained more than one token. A hand-calculated three-tap
  oracle exposed an exact error of 24 in both paths. Quantized forwarding
  also reached a late RoPE error for an overflowing position span instead of
  rejecting it before allocation and convolution-state mutation. Those three
  regression cases failed before the production repair and pass afterward.
- Repairs retain the preceding kernel-width-minus-one inputs for cached
  chunks, save the combined input tail, restart convolution state at position
  zero, and check quantized position arithmetic/context before mask or layer
  work. Public forwarding signatures, loader formats, LoRA behavior, and
  inherited architectures remain unchanged.
- Five new tests cover the exact component oracle and single-token restart in
  both towers, official dense hidden-state fixtures across mixed chunk
  lengths, quantized prefix equivalence, overflow/one-over rejection with
  exact cache recovery, and an accepted full-context boundary. The starting
  focused gate passed 38/38; the repaired focused gate passed 43/43. The final
  maintained run passed 143 transformer tests with five external-model tests
  ignored, 37 VLM tests, core unit/integration/doc tests, and 33 LFM2-VL example
  tests. No failed current-source gate remains.

Exact successful commands from the canonical checkout:

```powershell
cargo test --release --locked --offline -p candle-transformers lfm2 --lib
cargo check --locked --offline -p candle-core -p candle-nn -p candle-transformers -p candle-vlm
cargo check --locked --offline -p candle-examples --example lfm2 --example quantized-lfm2 --example lfm2-vl
cargo clippy --locked --offline -p candle-transformers --lib -- -D warnings
cargo test --release --locked --offline -p candle-core -p candle-transformers -p candle-vlm
cargo test --release --locked --offline -p candle-examples --example lfm2-vl
cargo fmt --all -- --check
pwsh -NoProfile -File scripts/lfm2-vl/verify-summary-bank.ps1
python -B scripts/lfm2-vl/verify-module-layout.py
git diff --check
```

Git for Windows Bash also ran `bash scripts/lfm2-vl/verify-mod-manifest.sh`
and `bash scripts/verify-fork-overlays.sh`: 164 LFM paths (17 modifications,
147 additions), fixture attributes, and all 236 paths across five overlays
passed at the pinned upstream baseline. Summary Bank routes and publication
paths did not change; their existing budgets and ownership remain valid.

Cargo ran offline with two build jobs, incremental compilation disabled, and
the existing D: target/temp directories. The repository's
`scripts/lfm2-vl/run-bounded-oracle.ps1` owned each process tree under an 8 GiB
Job Object limit. All nine launches, including the expected regression
failures, exited and their root PIDs were absent after cleanup. The final
source-file hashes were unchanged across the complete maintained gate.

The exact command arrays, exit codes, timings, memory observations, log
hashes, and candidate source hashes are sealed in
`artifacts/lfm2-cache/20261007-e7e19aff/verification-summary.json`, SHA-256
`f29bfb6cd565d6d75a015f47c46a946b296ca280bf68a45b0bd2cb4c42f8c4b3`.
Evidence remains ignored. No production download, model/CUDA run, WSL replay,
consumer change, release tag, or new production acceptance is implied.
The next existing work record is real LFM2.5-2.6B adapter qualification in
`TODO.md`: GenUni must supply immutable training/held-out evidence before
Edge's admitted base/adapter/base, resource, cancellation, and recovery gate.

Closeout rechecked all three current Rust source hashes, the sealed proof
summary and all nine receipts, and confirmed every prior owned root PID was
absent. A fresh public `git fetch origin main` observed local/remote parity at
the baseline above, an empty index, and exactly six task-owned modified paths.
Summary Bank already routes the implementations and tests; no route rewrite
or pack regeneration is needed. Referenced receipts/logs and the existing D:
build cache remain deliberately retained. Publication uses only
`.tools/gitpush.ps1 -Yes`, which reruns the native locked/offline gate on the
clean commit and verifies remote main before writing its separate ignored
receipt. That receipt, rather than the earlier working-tree proof, identifies
the saved commit. No release tag or deployment is part of this closeout.

AI-edited: 2026-10-07 | agent=Codex/root | model=unknown | effort=unknown | task=cached-forwarding | change=recorded bounded review, repaired defects, exact native verification, and remaining qualification boundary

## 2026-10-01 - Quantized LFM2 synthetic text-LoRA mechanics

- Added a bounded additive F32 low-rank path beside retained GGUF `QMatMul`
  projections. A complete GGUF reader hash binds the base identity before
  switching; canonical target inventory and a caller byte ceiling govern
  admission. Successful switches clear convolution and attention caches.
- The tiny verified GGUF test exercised base, two distinct synthetic
  adapters, return to base, failed switch preservation, malformed target,
  shape, dtype, alpha, finite-value, and byte-bound rejection. Native release
  `quantized_lfm2` tests passed 3/3; adjacent `lfm2_vl` tests passed 27/27.
  Native locked/offline CPU check of core, nn, transformers, VLM, and the
  quantized-LFM2 example passed. Formatting, summary-bank, LFM manifest, and
  rolling overlay verification passed. No trained 2.6B adapter, competence
  result, or CUDA adapter result is implied.
- Exact release test executable:
  `D:\CodexStorage\build\candle-qwen35-release\release\deps\candle_transformers-7d682dd44d99b7a3.exe`.
  Bounded check report:
  `artifacts/qwen35/cuda-lfm-lora-final-cpu-check.json`.

## 2026-09-27 - Pinned upstream integration with retained fork contracts

Integrated upstream aebc405d (17 commits beyond 7c2e8929) while preserving
ug/onig, all three feature overlays, CUDA/MSVC additions, Rust 1.97.1 and
historical receipt identities. Added a separate compatibility manifest and
exact-upstream default ownership gate, BF16 offset/tail cast regression, and
strict-Clippy launch-count correction. Native CPU, fixture, rollback, ONNX
and bounded synthetic CUDA proof is recorded in UPSTREAM_SYNC. WSL cache
availability remains a secondary-lane limitation; no new model receipt,
consumer pin, or tag is implied.

## 2026-09-21 — GPT-OSS observed-safe native performance packet

- Narrowed the optional performance track to an optimized-release native
  envelope at 2080 total tokens: 2048 prompt tokens plus a 32-token
  autoregressive reserve. The runner records release build/source identity,
  model/tokenizer hashes, GPU and Rust/Cargo runtime identities, and refuses
  larger-than-8192 target contexts before execution.
- Added checked static-plus-logical-KV-plus-transient-workspace accounting with
  the exact `20_000_000_000`-byte Edge ceiling, exact-boundary/one-over runtime
  coverage, fail-closed observed-device monitoring, explicit resource-limit
  stop reasons, and bounded cancellation and cleanup evidence. The existing
  CUDA executor and KV representation were intentionally left unchanged.
- The accepted owner-provided native packet
  `artifacts/gpt-oss/performance/bounded-release-packet-safe.json` passed the
  `8,512,2048` prompt cases with 32 autoregressive generated tokens. Its
  monitor peak was `19,723,714,560` bytes, below the exact ceiling; the runner
  and wrapper both reported `3/3` success and current post-run GPU use was
  835 MiB with no GPT-OSS process remaining. The model and tokenizer remained
  external and no Q8/default or 16k/32k production claim was made.
- The clean-source `8160`-prompt diagnostic is retained as superseded evidence:
  its sampled peak was `25,206,718,464` bytes, so logical accounting and runner
  success do not promote it past the physical ceiling. Focused verification
  passed PowerShell `16/16`, runtime admission `4/4`, CUDA
  performance-example tests `5/5`, release build, and the intentional
  `16384`-target refusal before model execution.

## 2026-09-21 — GPT-OSS bounded qualification harness

- Hardened the performance example and monitor around an explicit
  production-representative autoregressive profile. The runner now validates
  prompt/target/generated bounds before model execution, uses the requested
  target as the runtime sequence limit, requires weight/cache/total-device
  budgets, and cancels cooperatively at an overall deadline.
- Added greedy autoregressive generation with separate prefill/first-token/
  steady-decode timing, explicit actual prompt/generated counts, incremental
  runner and monitor evidence in a unique run directory, terminal success or
  non-success records, sampled GPU/host attribution, and post-unload recovery.
  Teacher-forced mode remains explicitly labeled.
- Added 10 model-free PowerShell qualification tests for invalid and
  over-target configuration, cancellation, monitor failure, stale output, and
  interruption after one completed case. The owner-artifact rerun then
  completed four of six declared autoregressive cases before its explicit
  45-minute deadline; its terminal evidence is `timeout`, with no final report
  or post-unload receipt, and partial evidence was not promoted to a success
  claim.

## 2026-09-21 — GPT-OSS Task 3 performance harness closeout

- Added the opt-in `gpt-oss-performance` CUDA example and
  `run-performance.ps1` monitor. The harness reports configured versus
  observed logical cache usage, cold load, warm inference rates, host/GPU
  samples, and post-unload cleanup deltas while requiring an explicit bounded
  target context.
- The earlier bounded native run was intentionally cancelled during session
  close and is historical partial evidence. The corrected owner-artifact rerun
  is recorded under
  `artifacts/gpt-oss/performance/runs/20260921T071321303Z-3cd84d87e5b8`; it
  completed 8, 512, 2048, and 8192 tokens, timed out during 16384 tokens, and
  wrote no final report or post-unload recovery receipt.

## 2026-09-20 — GPT-OSS Task 3 short parity boundary

- Added the bounded opt-in `gpt-oss-short-parity` CUDA example, its mandatory
  external `_logits_` runner script, and a compact hash-bound reference fixture.
  The runner records baseline/candidate Git identity, exact input hashes,
  tokenizer IDs, reference build identity, CUDA device, and cleanup fields on a
  successful receipt; dirty candidates are explicitly marked
  `uncommitted_candidate`.
- The reference parser follows llama.cpp b11026's normalized log-probability
  format, including its max-minus-16 lower-tail clamp. Candle raw logits are
  stably log-softmaxed before comparison. A Windows main-thread stack overflow
  in the 1 MiB model and GGUF hashing buffers was fixed by moving those buffers
  to the heap.
- The comparison uses a predeclared robust criterion: exact top-1 agreement,
  top-k union log-probability error <= `0.25`, full-row mean error <= `0.01`,
  and probability-space total variation <= `0.01`. The supplied native run
  passed prefill and both decode stages, cancellation rollback, deterministic
  reset/replay, and registry teardown. Prefill's raw full-row maximum remains
  `0.4869547` in the clipped tail, while the bounded top-k/mean/TV metrics pass;
  the successful receipt is `artifacts/gpt-oss/short-parity/receipt.json`.
  The implementation is checkpointed locally; guarded remote publication is
  handled by the current follow-up.

## 2026-09-20 — GPT-OSS Task 3 wire, ownership, and CUDA hardening

- Normalized serialized GGML MXFP4 blocks at the GGUF boundary into Candle's
  adjacent-nibble packed representation. Unit coverage exercises every one of
  the 32 coordinates, mixed signs and scales, and the discriminating high-
  nibble lane; the internal packed path remains unchanged.
- Reworked GGUF loading to retain one identity-verified file handle from
  admission through `load_weights`, deny Windows write/delete sharing, read in
  cancellable bounded chunks, and avoid per-tensor reopen/rehash. The retained
  handle survives same-size path replacement, and the registry lease remains
  held by the live model/runtime owner until teardown.
- Added real serialized fused/split GGUF fixtures that compare loaded packed
  values, expert contributions, and CPU logits against an independent wire
  decoder; the CUDA lane repeats the output comparison. Added delayed CUDA
  cancellation/non-finite-output recovery and validation of every public
  `GptOssCudaConfig` field before device setup.
- Native Windows/MSVC verification passed the focused CPU lane `37/37` and the
  CUDA lane `45/45`, each with one ignored external-artifact test. The
  owner-selected external artifact test passed in `613.20s`, including pinned
  identity admission, full assembly, model construction, and lease release.
  No model bytes were added to the repository and no commit or publication was
  made.

## 2026-09-20 — GPT-OSS Task 3 packed CUDA executor

- Added the opt-in `cuda`-feature-gated `GptOssCudaModel` with explicit device,
  F32 activation, static-weight, sequence, and logical KV-cache selection plus
  typed unsupported-dtype, unavailable-device, resource, overflow,
  cancellation, backend, invalid-input, and kernel failures.
- Added a fresh Candle-native CUDA kernel that consumes device-resident U8
  MXFP4 blocks and U8 E8M0 scales for both expert projections. No dense
  expert-weight fallback or Q8/LFM2-VL default change was introduced.
- Preserved failure-atomic cache commits across cancellation and forward
  errors; exact admission occurs before forward mutation, and reset/eviction
  drops owned cache tensors for retry. Task 2's RAII load-registry contract
  remains unchanged and no worker process is created.
- Native Windows/MSVC proof used Rust/Cargo 1.97.1, CUDA/nvcc 13.3, NVIDIA
  driver 616.92, and an NVIDIA GeForce RTX 4090 with 24,564 MiB. The
  digest-pinned Task 2 oracle passed direct packed output, attention/router
  component traces, uncached/cached logits, exact `19,416` static logical
  bytes, `3,264` packed bytes, `128` cache bytes/token, cancellation rollback,
  exact four-token/512-byte admission, one-over rejection, and eviction/retry
  at absolute tolerance `1e-4`.
- Focused feature-gated GPT-OSS verification passed `30/30`; the product
  GGUF remains absent, so exact-model, tokenizer, production, cross-device,
  and quantized-text claims remain unmade. The next ordered task is
  quantized GPT-OSS text plus split dense MMProj.

## 2026-09-20 — GPT-OSS Task 2 independent CPU and resource proof

- Added the digest-pinned `synthetic-gpt-oss-task2-oracle-v1` fixture: 2,690
  raw bytes, SHA-256
  `db79441a688bce500217635051372270fce02b7e6f8f03d769855ac290d4ab04`,
  generated by the standalone Python 3.13.3 / NumPy 2.3.3 scalar reference.
  It covers packed expert output, router selection, attention transitions,
  uncached logits, and cached prefill/decode logits at absolute tolerance
  `1e-4`.
- Added opt-in `GptOssResourceLimits` and exact logical KV accounting,
  `GptOssCancellationToken` prefill/decode rollback, logical/capacity usage
  reporting, and `GptOssLoadRegistry`/GGUF RAII ownership with duplicate
  rejection, cancellation cleanup, failed-load retry, and completed-load
  release.
- Focused native verification passed 27/27 GPT-OSS tests, including exact
  four-token/512-byte and one-over admission cases, cancellation/reset buffer
  release, and zero active/loaded ownership after load cleanup. The exact
  product GGUF, tokenizer, parity, and CUDA remain unclaimed.

## 2026-09-19 — GPT-OSS C0/C1 source and Candle-owned publication guard

- Committed the experimental, model-free GPT-OSS C0/C1 source boundary as
  `6a43f5289f98f135d3406a3b957e1d94a22c3cae`: local checkpoint rejection,
  packed U8 MXFP4 retention/on-demand CPU decoding, selected-expert parity,
  synthetic forward/cache equivalence, deterministic reset, and bounded
  failure rollback. No production checkpoint, tokenizer, download, CUDA path,
  or product-default change is claimed.
- Replaced the repository's missing/ignored publication helper with tracked,
  Candle-owned `.tools/gitpush.ps1`, askpass, and native verification scripts.
  `.tools/.secrets/` remains ignored. The helper stages and commits nothing,
  requires clean `main`, proves fast-forward ancestry, verifies a fixed commit
  and tree, rejects verifier drift and remote races, and writes its receipt
  only after exact remote-tip confirmation.
- Verification before delivery: GPT-OSS 14/14; transformer library 105/105;
  affected checks and warnings-denied Clippy; PowerShell syntax; summary bank;
  LFM2-VL 163-path, GPT-OSS 17-path, SnapFlash 20-path, and 183-path union
  manifests; plus four isolated gitpush integration cases. The final guarded
  helper reruns the complete native locked/offline publication gate.
- The first real helper invocation failed closed before push because a blanket
  workspace check required uncached `arrow-array 59.3.0` for the unrelated
  `candle-datasets` lane. The fixed gate now runs the documented maintained
  core/NN/transformer/VLM and three LFM example checks, transformer Clippy,
  maintained library tests, LFM2-VL example tests, and all context/inventory
  guards without fetching optional dataset dependencies.
- The broader maintained-library test lane then exposed one tokenizers 0.23
  `unused_must_use` warning in the LFM2-VL test tokenizer. The fixture now
  asserts successful special-token registration instead of discarding the
  fallible result; no production signature or behavior changed.

## 2026-09-18 — S3 merge of `7c2e8929` and local S4 gates

- History-preserving `--no-ff` merge `25d676f5663f152cf9371b405236d75fe110d14f`
  of exact Hugging Face `#3950` `7c2e89295dad4aeebc6ef7a92c255360b6957c2c`
  onto `238cc176…`. Rejected later `#3952` fancy-regex and `#3954` Remove ug.
- Conflicts in `rust-ci.yml` and `custom_op_tests.rs` kept overlay `--locked`
  / `cuda_i32_to_f32_cast` and took upstream `--all-targets` / InplaceAdd.
  `candle-ug` remains; examples still request `tokenizers` `onig`.
- Lock refresh: `hf-hub 1.0.0`, `tokenizers 0.23.2` from declared `0.23.1`.
- Overlay union vs the new base: 169 paths, 158 LFM / 20 SnapFlash / 13
  shared. Live verifier default is `7c2e8929…`. Frozen 0.2.0 receipts still
  encode `6f74e7c`.
- Tokenizers 0.23 `add_special_tokens` now takes owned tokens. LayerNorm
  keeps HF `weight`/`gamma` aliases and restores Init fallback so native
  fixtures still load.
- Checks: four-crate and three LFM example `cargo check --locked --offline`;
  `candle-vlm` tests; `lfm2-vl` example 33/33; SnapFlash mutable tests 2/2
  with `test-utils`; `custom_op_tests` 4/4. Model-free Edge API/CLI CPU and
  CUDA `cargo check` passed only with throwaway Edge `tokenizers` 0.23/`onig`.
  Current Edge pin remains `238cc176…`. Live model/CUDA parity and 3B proof
  were not rerun. C0 was not opened. `origin/main` later published this
  candidate at `4c1feb82eccd60a14f9f00f84ef6c9bdedcddd06`.

## 2026-08-21 — 3B and direct-Q8 proof contract

- Locked the official `LiquidAI/LFM2.5-VL-3B` native snapshot at
  `5a414ead75d45db003906d06fb62bd5b6846cec0` and the official
  `LiquidAI/LFM2.5-VL-3B-GGUF` repository at
  `3e0e828198e2abb75a957ad823f5d691c13f0f28`, including exact file sizes,
  SHA-256 identities, memory bounds, tokenizer markers, processor limits, and
  the actual 3B architecture values. No production payload was retained.
- Added config-only 3B validation, snapshot code-inventory rejection, and
  hash-bound custom-code admission. The exact pinned snapshot has no Python
  model files and an empty `auto_map`, so its policy remains
  `trust_remote_code=false`; the model-card conflict is recorded in D-0061.
- Added a separate direct-GGUF `hybrid-trace` receipt containing projected
  image embeddings, prefill/decode logits, input identities, execution mode,
  Q8 retention count, generated IDs, and cache-reset evidence. Added the
  dense-versus-native-Q8 comparator with identical-input, positive-retention,
  projector-cosine `0.9999`, and logit-drift `2e-2` gates.
- Focused verification passed: Python reference tools `36 passed, 4 skipped`
  and `cargo test --locked --offline -j 2 -p candle-examples --example
  lfm2-vl` `33/33`. This closes the implementation/fixture subtask only; the
  external 3B native and official 400M Q8 production receipts remain active
  in `TODO.md` and are not claimed here.

## 2026-08-20 — WSL2 toolchain and portable baseline replay

- The pinned `1.97.1-x86_64-unknown-linux-gnu` toolchain was already present
  in `NVIDIA-Workbench` when checked; `cargo`, `clippy`, `rustfmt`, and
  `rust-std` components were verified. No broader toolchain or environment
  mutation was needed.
- Ran the repository command with locked/offline CPU policy:
  `CARGO_BUILD_JOBS=2 CARGO_NET_OFFLINE=true bash
  scripts/lfm2-vl/verify-baseline.sh`. The complete WSL2 replay passed,
  including formatting, all required crate/example checks, module layout,
  diff gates, and the 156-path mod manifest. No model execution or download
  occurred.
- Replay window: `2026-08-21T01:14:10Z`–`2026-08-21T01:15:53Z`; verifier-only
  Cargo.lock SHA-256:
  `9b7aa15899ae8acf7b1a09b951ddba2f16462137eee2fed0db863a9d84707175`.

## 2026-08-20 — Closing-session verification and direct-main publication

- Re-ran the native Windows closeout gate with Rust/Cargo 1.97.1: formatting,
  locked/offline checks for `candle-core`, `candle-nn`,
  `candle-transformers`, `candle-vlm`, and the `lfm2`, `quantized-lfm2`, and
  `lfm2-vl` examples passed.
- Re-ran focused tests: LFM2 transformer 36/36, `candle-vlm` 37/37, and the
  `lfm2-vl` example 32/32. Workspace warnings-denied Clippy and the locked /
  offline workspace test/doc-test lane excluding live-HTTP `candle-datasets`
  and aggregate `candle-pyo3` also passed.
- Revalidated the summary bank at 31 groups and 129.8 KiB default union, the
  156-path LFM2-VL manifest, and the 167-path two-overlay union. The scoped
  incomplete-logic audit classified remaining `unwrap`/`expect` hits as
  test-only fixture assertions except for the documented deprecated legacy
  LFM2 conversion panic boundary; no active export/import defect was found.
- Committed the reviewed eight-file closeout as
  `04e0a224c54bdc28b1fe2a7f2edb8285efa0346b` with tree
  `793d6296bc460bf61be916a45bbb0c6c8056a102`. Direct publication through the
- guarded `.tools/gitpush.ps1` then recorded the final documentation head
  `b5bed850f6262a335798cb1d4ff4aafece267d40` with tree
  `b54af02d434be4a6c11f7f8810363043249eb436` on both local and remote `main`.
  No tag, hosted release, or repository-rule mutation is included.

## 2026-08-20 — Repository integrity and current-state reconciliation

- Replayed the native focused gate with Rust/Cargo 1.97.1: formatting, locked
  offline checks for the four affected libraries, and the `lfm2`,
  `quantized-lfm2`, and `lfm2-vl` example checks passed.
- Replayed focused tests: `candle-vlm` 37/37, the LFM2 transformer slice
  35/35, and the `lfm2-vl` example 32/32.
- Replayed the broader native gate: locked/offline workspace check,
  warnings-denied workspace Clippy, and workspace tests/doc-tests excluding
  the live-HTTP `candle-datasets` tests and `candle-pyo3` from the aggregate
  lane all passed. The direct `candle-pyo3` package test also compiled and
  passed with Python 3.13 (0 tests discovered).
- Revalidated the 31-group summary bank, both overlay manifests, the
  repository-wide 167-path union, and all registered module-layout splits.
  Removed one accidental `lfm2_vl/config.rs` member from the text-only route
  and made the public `candle-vlm` help command explicitly locked/offline.
- Audited the active overlay exports, imports, incomplete-logic markers, and
  research/architect inbox locations. No broken active export, production
  stub, or inbox drop-in was found; the broader upstream panic/stub inventory
  remains represented by the existing conditional TODO groups.
- Confirmed local `main` and `origin/main` both resolve to
  `4c1b548f1484c19cd247d4443405b485a7fb7e4c`. This pass did not tag, publish,
  download production assets, run CUDA/model parity, invoke hosted CI, or
  change the release boundary.
- The optional WSL2 replay was attempted with the repository baseline script
  but stopped before project verification when `rustup` tried to sync the
  missing pinned Linux 1.97.1 toolchain. No implicit toolchain download was
  allowed, so the WSL lane remains unproven for this pass.
- Completed the LFM2 configuration compatibility slice: the legacy public
  `Lfm2Config::into_config` method now carries a deprecation warning while
  retaining its signature for validated downstream callers; maintained
  in-tree loading uses `try_into_config`, and the existing malformed-dimension
  regression remains the proof that malformed parsed configuration returns an
  actionable error before model construction. A test-only valid-conversion
  parity regression exercises the retained legacy API. Decision D-0060 records
  the compatibility boundary and the exact caller inventory.

## 2026-08-16 — Closing-session verification and publication boundary

- Replayed the focused closeout checks: `candle-vlm` 37/37, the LFM2
  transformer slice 35/35, the `lfm2-vl` example 32/32, summary-bank
  validation, and bundled module-layout validation all passed.
- Verified with the elevated read-only WSL lane that `main` and `origin/main`
  both resolve to `b4e1aacf4c531fe6e6e1844e4c74451ecef02fed`.
- Invoked `.tools/gitpush.ps1 -DryRun -Yes` through its required WSL Git path.
  The first attempt correctly refused publication because the five reviewed
  documentation/context files were uncommitted. After explicit closeout
  authorization, those files were committed as
  `725799329a077e81c5fdbf3275f865f7eac456f3`; the guarded helper then pushed
  and verified `origin/main` at that exact head. No token was read directly.
- Process cleanup found no running Candle, LFM2, Cargo, or Rust compiler
  processes to terminate.

## 2026-08-16 — Repository integrity revalidation and context-route rebalance

- Revalidated the current owned LFM2-VL/SnapFlash source boundary with native
  Windows formatting, locked offline crate/example checks, focused tests,
  summary-bank validation, bundled module-layout verification, Markdown target
  checks, release-receipt tests, preflight smoke, and bounded-oracle smoke.
- Confirmed the public `candle-vlm` and transformer/example export surfaces
  compile and that the frozen LFM2-VL feature path has no production stubs or
  broken imports. Kept the legacy infallible `Lfm2Config::into_config` boundary
  unchanged under decision D-0059 and routed it as a post-release
  compatibility task because changing its public contract requires a separate
  compatibility decision.
- Added the focused `issue__lfm2_config_compatibility` summary-bank group and
  removed the large recurring failure log from two routes that already contain
  their operational owners. The dedicated oracle-containment route still keeps
  the failure log for incident work.
- Environment boundary: the current shell has no `python` command, so the
  module-layout check used the bundled session Python explicitly. Git status,
  diff, and the WSL replay were unavailable because this linked worktree points
  at a Linux `.git` path that the managed environment cannot resolve. No source
  publication or destructive Git action occurred.
- Verification: `candle-vlm` 37/37, LFM2 transformer slice 35/35, LFM2-VL
  example 32/32, release receipt 22/22, summary bank 31 groups, module layout,
  Markdown targets 18/18, formatting, affected crate/example checks,
  preflight smoke, and bounded-oracle smoke passed.

## 2026-08-11 — P3.3 official 1.6B bounded Python component trace

- Rehashed the exact pinned regular-file snapshot immediately before tracing;
  the eight-file total remained 3,198,084,631 bytes and the artifact-manifest
  SHA-256 remained
  `b8d582c40214a1a8df82f21ece21fb683a5e5377c7c03b4fba0e97feb865e585`.
  Reused `trace-gradient-256.png` (SHA-256
  `f902f8d2e47e53eafac86831cfc692001dc15870eb81d57abc3128f048d2efca`), the
  prompt `Describe this image.`, CPU F32, seed 0, and three cached decode
  steps.
- Ran the pinned Python executable (SHA-256
  `b2c836c52cdf063180b9ee76f67ac42946101b79ac457f3494035a67c090d961`)
  through `run-bounded-oracle.ps1` with a 24 GiB Job Object and 7,200-second
  timeout. PID 28560 exited 0 in 28,505 ms; peak Job memory was
  14,482,644,992 bytes and exact PID cleanup was recorded in
  `C:\DevStuff\candle-oracle\evidence\p3-1.6b-python-trace-owner-20260811T210231Z.json`.
  The 762-byte combined log SHA-256 is
  `a85229de763b4ac459100d03fdbd6165a5fa99a2247eb52ec6ff1bc8c6ba973c`.
- External bundle
  `C:\DevStuff\candle-oracle\evidence\python-trace-1.6b-20260811T210231Z`
  validates with 51 tensors, 182,528,392 safetensors bytes, payload SHA-256
  `184d62de07a1b72c8e6a0190b05ef15ff7361c2a029fe5fc2c04a0e17ebbb2f2`, 80
  input tokens, 64 projected image tokens, exact cache reset (`max_abs=0`),
  unchanged artifact manifest, and `weights_serialized=false`. Pinned
  reference tests passed 81/81.
- A recreating Codex-owned build task was resolved by identity-checking and
  stopping its PowerShell owner shell; the final clean postflight at
  `C:\DevStuff\candle-oracle\evidence\p3-1.6b-python-trace-postflight-clean-20260811T210659Z.json`
  recorded zero model/build families, 43.5 GiB available physical memory,
  47.4 GiB commit headroom, and 23,438 MiB GPU free. P3.4 native trace is the
  next active gate.

## 2026-08-11 — P3.2 official 1.6B bounded load-only admission

- Rehashed the exact pinned regular-file snapshot immediately before the native
  run. The eight-file total remained 3,198,084,631 bytes and the artifact
  manifest SHA-256 remained
  `b8d582c40214a1a8df82f21ece21fb683a5e5377c7c03b4fba0e97feb865e585`.
- A fresh census found a Codex-owned Cargo/Tauri tree. PID 24676 was verified
  by name, stable MSVC executable path, creation time, parent chain, and
  descendants before `taskkill /PID 24676 /T /F` stopped only that exact tree.
  Codex, ChatGPT, PowerShell, unrelated helpers, and model processes were not
  targeted; every captured build PID was absent after three seconds.
- The recorded release executable was
  `C:\DevStuff\candle-mods\target\release\examples\lfm2-vl.exe`, 10,230,272
  bytes, SHA-256
  `338ebcbf02dbac13fabf6ce9115bdb3a91fc3316a84a9c23e1ad304fbd900d9a`.
  Direct CPU load-only execution through `run-bounded-oracle.ps1` used a
  12 GiB Job Object, 7,200-second timeout, executable-scoped concurrency, and
  suspended assignment. PID 15792 exited 0 in 2,264 ms; peak Job memory was
  6,433,579,008 bytes and the PID was absent after cleanup.
- The loader reported 589 tensors, one shard, CPU F32 vision/text, expected
  vision/projector/language roots, tied output, and tokenizer image token 396.
  No inference or trace payload was generated. External owner evidence is
  `C:\DevStuff\candle-oracle\evidence\p3-1.6b-native-load-owner-20260811T204250Z.json`;
  its 668-byte combined log has SHA-256
  `8c8395c2da88d76848fc66830a50c42bfee02b88e291bb27592808ae8acaee3e`.
- Postflight found no Cargo/rustc/rustup/cargo-tauri/llama/LFM2-VL process,
  50,953,560,064 bytes available physical memory, 55,951,667,200 bytes commit
  headroom, and 23,430 MiB GPU free. P3.2 is complete; P3.3 Python component
  tracing is the next active gate.

## 2026-08-11 — P3.1 official 1.6B snapshot acquisition and admission

- After explicit owner approval, replayed the no-network acquisition plan for
  `LiquidAI/LFM2.5-VL-1.6B@919fde3d022e3f90a4716006f993938ee8c2eb97`.
  It re-established schema 2, eight files, 3,198,084,631 total bytes, the
  public/no-token and Xet-disabled serial-transfer policy, 213,124,534,272
  bytes free, and absent snapshot, cache, manifest, and staging paths.
- Waited for a sustained zero-Cargo/rustc/llama window without terminating
  another task, then ran the exact pinned Python through the Windows Job Object
  owner with a 2,147,483,648-byte ceiling, 7,200-second timeout, and
  executable-scoped concurrency. PID 22940 exited 0 in 129,190 ms, peaked at
  75,395,072 Job bytes, and was absent after cleanup.
- Atomically published the external regular-file snapshot at
  `C:\DevStuff\candle-oracle\lfm2-vl-1.6b-919fde3d` plus its acquisition
  manifest. An independent full-file pass rehashed all eight direct regular
  files and proved the 3,193,334,216-byte `model.safetensors` SHA-256
  `7fc7458e4382fc6e558cfdda45857fbf9ab5b40a8bf199c9cd073003b14ac26d`.
  No partial snapshot, manifest stage, or incomplete cache file remained.
- Retained the 4,818-byte acquisition manifest at SHA-256
  `a080891c8d1099d58a01377af258ef04898f808eed0fcf4fbe718d4698f4b732`,
  the 4,958-byte combined log at SHA-256
  `0d4357d9c532ba943ec8ad5c495c733734652f7cd38cc4ca5d0de101ae16b1f3`,
  and the 1,724-byte owner record at SHA-256
  `631fb14581ef89f53c983ae2c77ff444f889d16a42bc8b5c3dede52c760a9380`.
  Evidence records `network_policy=permitted-cache-aware`,
  `network_used=null`, atomic publication, and `model_loaded=false`.
- Postflight retained 46,482,870,272 available physical bytes,
  48,465,375,232 bytes commit headroom, 199,416,389,632 bytes disk free, and
  23,523 MiB GPU memory free. No llama or exact acquisition interpreter
  remained. P3.2 load-only inspection was not started.

## 2026-08-11 — Direct-main integration and integrity release closeout

- Attached the formerly detached Windows-linked edit worktree to local `main`
  through WSL Git. The historical `feat/lfm2-vl-mmproj` branch remains owned by
  `/home/workbench/code/candle-lfm2-vl` at checkpoint
  `c9b60f0b906fa8fe70423295e2e1164648a8fa53`.
- Fetched GitHub main at `6f74e7c390c717f8fd34f23ce02aceb058173370`.
  Its nine post-0.11 upstream commits changed 29 paths and did not overlap the
  mod's nine fork-origin files. Checkpoint
  `a83acf13d2b6bff6528e8b8c87209500f6fbc85c` captured the reviewed integrity
  slice; merge checkpoint `2b1d9e80de06b251b2fe5f25e51c17d56db86591`
  then preserved both histories without conflict or force.
- Made `main` the single owner-reviewed publication line with no PR. Added an
  ignored WSL-aware `.tools/gitpush.ps1` that refuses dirty, detached, behind,
  diverged, wrong-remote, tracked-token, or non-main state and never stages,
  commits, merges, rebases, creates a repository, or force-pushes.
- Rebased `MOD_MANIFEST.md` and its verifier on the exact integrated upstream
  main commit. The overlay remains 91 paths: 9 fork-origin modifications and 82
  mod-owned additions; inherited upstream changes are no longer misclassified
  as mod files.
- The first PowerShell 7 bounded-owner replay exposed an owner-exit test race:
  PID visibility preceded Job Object assignment, so the test itself could kill
  the wrapper too early and strand its suspended 2 MiB fixture child. The exact
  PID was verified and terminated, the smoke gained a child-written
  post-resume handshake plus exact failure cleanup, and PowerShell 7.6.4 and
  Windows PowerShell 5.1 both passed the corrected bounded-owner and preflight
  suites. Failed-test temp directories were removed after PID absence.
- Fixed both actionable strict-Clippy `manual_contains` findings in mod-owned
  VLM validation. Strict Clippy then passed the affected libraries and
  LFM2-VL example with only compatibility-sensitive
  `manual-is-multiple-of` and indexing-clarity `needless-range-loop` allowed.
- Post-merge native Windows verification passed formatting; locked/offline
  checks for core, NN, transformers, VLM, and all three LFM2 examples; all core
  integration/doc lanes; transformer 58/58, generation 5/5, NMS 8/8, VLM
  29/29; and LFM2-VL example 29/29. The exact Windows oracle environment and
  81-test Python reference suite also passed in this release task.
- No production model, llama.cpp process, CUDA workload, package installation,
  hosted CI, PR, broad stage, force-push, or secret-value inspection occurred.
  The separately approved 1.6B acquisition and subsequent CPU proof remain the
  product next task.

## 2026-08-11 — Guarded 1.6B snapshot acquisition made source-complete

- Added a fail-closed acquisition owner for the eight exact files at
  `LiquidAI/LFM2.5-VL-1.6B@919fde3d022e3f90a4716006f993938ee8c2eb97`.
  It admits 3,198,084,631 bytes only after a 12 GiB disk check, uses serial
  public/no-token Hub requests, disables the installed Xet parallel-chunk
  backend before Hub import, verifies pinned Git-blob or LFS identities while
  streaming, and atomically publishes a clean external regular-file snapshot
  plus manifest without replacing a path that appeared after planning.
- Kept resumable provider data in a separate caller-owned cache and rejected
  repository-local, secret-tree, root, linked/reparse, nested, or pre-existing
  publication paths. Failed identity or manifest writes leave no published
  snapshot.
- Removed public downloader and artifact-builder callbacks after diff review
  showed they could bypass the enforced transfer/verifier path while emitting
  production-shaped evidence. Tests now replace private module boundaries.
- Versioned acquisition evidence to schema 2 so network permission is distinct
  from observation: plans prove disabled/false, while cache-aware execution
  reports permitted/unknown instead of claiming a request occurred.
- Added fail-closed stale-stage detection, a PID-bearing staging name,
  stale manifest-stage detection, post-cache path revalidation,
  returned-source containment inside the named cache, resumable-cache
  preservation on caught transfer failure, and an actionable diagnostic when
  manifest publication and snapshot rollback both fail.
- Replaced check-then-`os.replace` publication with exclusive primitives: the
  snapshot uses Windows no-replace rename or Linux
  `renameat2(RENAME_NOREPLACE)`, while the flushed manifest uses an atomic
  no-clobber hard link. Race-created owner paths are preserved, duplicate
  verifier records fail before publication, and rollback uses the same
  no-clobber directory primitive.
- Sanitized downloader failure propagation to filename plus exception class and
  suppressed the provider cause so programmatic tracebacks cannot retain signed
  transfer URLs.
- Defined the separately approved real transfer as a direct invocation of the
  existing Job Object owner with a 2 GiB ceiling, 7,200-second timeout,
  executable-scoped concurrency, retained external log/evidence, and resumable
  cache on termination; any unmatched snapshot-stage, manifest-stage, output,
  or manifest state is non-admissible and blocks retry for inspection.
- Split package responsibility at the real runtime boundary: acquisition
  planning is stdlib-only, the real downloader checks only
  `huggingface-hub==1.5.0`, and the full Torch/Transformers oracle lock remains
  mandatory only for model loading, trace generation, and tensor comparison.
- The native Windows read-only plan passed with all three destinations absent,
  eight exact files, no network, no model load, the explicit Xet-disabled HTTP
  transfer policy, schema-2 disabled/false network evidence, and
  243,618,676,736 bytes free.
  The focused offline acquisition suite passed 27/27; the complete pinned
  reference suite passed 75/75 in 18.79 seconds with the exact 42-distribution
  lock and compileall green. A native Windows manifest race regression and a
  WSL Linux no-clobber smoke passed. No model payload was downloaded or loaded.

## 2026-08-11 — Native Windows oracle pin made installable

- Found a real setup contradiction before package installation: the local
  per-user interpreter is Python 3.10.10, while the single 3.10.12 oracle pin
  has no official Windows binary distribution.
- Split only the interpreter pin by supported platform: official Python
  3.10.11 for native Windows and the already-proven Python 3.10.12 resolved
  lock for Linux. All Torch, TorchVision, safetensors, Transformers VCS, Hub,
  tokenizer, regex, Pillow, and pytest pins remain unchanged.
- Added `verify_environment.py`, which reports exact installed and expected
  versions plus runtime/test mismatches without importing Torch or loading a
  model. The existing 3.10.10 interpreter was directly probed and correctly
  reports every production dependency missing.
- Downloaded the official Python 3.10.11 x64 installer from Python.org,
  verified its valid Python Software Foundation Authenticode signature and
  SHA-256 `d8dede5005564b408ba50317108b765ed9c3c510342a598f9fd42681cbe0648b`,
  and installed it side by side without PATH changes or replacing 3.10.10.
- Created the ignored project `.venv`, installed only the exact CPU oracle/test
  pins, and verified every version plus the Transformers commit. The complete
  reference suite passed 40/40 in 23.17 seconds with tiny fixtures only.
- Promoted the exact `pip freeze --all` result to
  `requirements-reference-windows.txt`. No model weight was downloaded or
  production checkpoint loaded; the bounded P1-C dry load remains next.

## 2026-08-11 — Shared snapshot identity enforced at comparison

- Closed a production-proof gap where the Python oracle could be pinned to an
  external snapshot while the comparator still accepted missing native model
  identity fields.
- Production tracing now requires and hashes the external regular-file
  `--model-dir` before model import, loads model and processor from that path
  with local-only resolution, refuses download mode, and records the artifact
  manifest in the trace.
- The comparator now requires Candle's consumed config, processor, tokenizer,
  safetensors index, and weight evidence to match the oracle manifest by direct
  filename, byte count, and SHA-256 before tensor files are opened. Ambiguous,
  missing, unexpected, duplicate, or content-mismatched inputs fail closed.
- Both lanes now hash their model inputs again after inference and refuse
  evidence output if the snapshot changed during the trace.
- Corrected the cross-lane prompt contract: the Python oracle records original
  user text separately and promotes the official rendered chat-template text
  to the compared `prompt`; native replay must consume that exact value. This
  removes a would-be token-ID mismatch between templated Python input and raw
  Candle input before the first production run.
- Added the native all-ones attention-mask tensor and made the complete
  `stage.*` inventory an exact comparator contract. Optional configured stages
  can no longer vanish merely because the comparator previously intersected
  bundle inventories.
- Verification used bundled-Python compile/import and dependency-free matching,
  mismatch, and revalidation regressions; native formatting/checks; the
  LFM2-VL example suite at 28/28; and the complete core/transformer/VLM suite.
  No production weights, model inference, download, or package installation
  occurred; the official 450M numerical gate remains open.

## 2026-08-11 — Artifact identity ambiguity hardening

- Hardened `tools/lfm2_vl/reference/inspect_artifact.py` so malformed pinned
  file lists, duplicate paths, NUL-containing names, invalid indexed tensor
  names, and shard path traversal fail before any checkpoint bytes are hashed.
- Verification: bundled Python import/compile checks and dependency-free
  artifact identity regressions passed. No production checkpoint was read,
  installed, or downloaded.

## 2026-08-11 Reference bundle path-identity hardening

- Closed a validator gap in `tools/lfm2_vl/reference/tensor_dump.py`: manifest
  filenames are now required to be direct regular files in the bundle root.
  Absolute paths, traversal/nested names, directories, and symlinks are
  rejected before metadata or tensor bytes are hashed or opened.
- Malformed non-object manifest and metadata JSON now returns an actionable
  validation error instead of falling through to an attribute failure.
- Added stdlib-only `tools/lfm2_vl/reference/inspect_artifact.py` for the next
  P1-B gate. It requires explicit production opt-in, hashes only the pinned
  local regular files, supports a bounded indexed-shard path, and writes a
  small external manifest without serializing payloads.
- Added a dependency-free regression for manifest path escape and routed the
  owning manifest/tensor/test files through `workflow__reference_fixtures`.
- Verification: bundled Python 3.12.13 imports and AST parsing passed; the
  path-escape regression passed directly; no Torch, model, network, or
  production trace was used. The exact pinned pytest lane remains owner-managed
  and unavailable on this host. A disposable eight-file snapshot produced a
  valid 450M artifact manifest and atomic external write.

## 2026-08-11 Cross-version summary-bank verifier repair

- Fixed `scripts/lfm2-vl/verify-summary-bank.ps1` so its no-argument entry
  point does not evaluate `$PSScriptRoot` during parameter binding and its JSON
  parser works on both PowerShell 5.1 and 7 without the newer `-AsHashtable`
  parameter.
- Verification: the verifier passed under native PowerShell 7.6.4 and Windows
  PowerShell 5.1, with all route budgets below the configured 256 KiB ceiling.

## 2026-08-11 Cross-version disk census repair

- Fixed `scripts/lfm2-vl/preflight.ps1` where Windows PowerShell 5.1 exposed
  zeroed `Get-PSDrive` counters. It now falls back to
  `System.IO.DriveInfo`, records the selected source, and keeps the existing
  read-only/admission contract.
- Extended `test-preflight.ps1` to require a recognized disk source and a
  positive free-space value. Native PowerShell 7.6.4 and 5.1 smoke runs pass;
  no model or inference process was launched.

## 2026-08-10 Gknome inventory-boundary integration replay

- Extended the separate Gknome adoption source to prune generic `artifacts/`
  and `.pytest_cache/` trees before hashing, added its Candle-shaped regression,
  and refreshed its derived template manifest after the reviewed template-test
  edit made the previous metadata stale.
- The fixed source passed 49 adoption assertions, 53-file/77-link documentation
  integrity, 150 current-state assertions, and a 22-group context audit. The
  refreshed Candle dry run `20260811T032224Z-4a87c2b8` returned blocked with zero
  applied files, `existing_repository=true`, exactly four project-authority
  conflicts, 13,064 inventoried files, 12,563 included files, and zero included
  `artifacts/` or `.pytest_cache/` paths. No Candle files were applied.

## 2026-08-11 Gknome state reconciliation

- Reconciled the current Gknome source identity to clean commit `c93be64` and
  corrected the Candle entry point/backlog to distinguish the inventory-clean
  dry run from its four remaining authority conflicts.
- A fresh adoption test attempt was not promoted to proof: the managed task
  can read the external OneDrive checkout but cannot write its ignored
  `.artifacts/proof/adoption.json`, so the test exited before assertions. The
  prior 49/53/150/22 proof remains the last recorded result; no source or
  proof file was modified.

## 2026-08-11 Reference-environment contract clarification

- Documented the purpose of every direct Python oracle pin and separated
  runtime, compatibility, transitive, and test-only responsibilities. The
  README now states plainly that these packages are not Candle Rust runtime
  dependencies and that config-only/header/bundle checks remain available
  without the heavy oracle stack.
- Corrected the requirements comment that implied a Python 3.10–3.14 range;
  the production guard and resolved lock require Python 3.10.12 exactly.
- Verification: bundled Python `py_compile` passed; stdlib-only 450M config
  inspection passed; the production guard refused the unpinned environment at
  exit 2 before model import; summary-bank verification passed. The focused
  pytest suite could not run because the bundled Python has no pytest, and the
  mod-manifest verifier stopped at exit 2 because this Windows checkout cannot
  resolve its WSL-owned baseline Git metadata; neither gap was masked.

## 2026-08-11 Bounded memory-probe fallback

- Hardened `run-bounded-oracle.ps1` so the host-memory ceiling no longer
  depends exclusively on `Get-CimInstance Win32_ComputerSystem`. Restricted
  Windows hosts now use `GlobalMemoryStatusEx`, record the selected source in
  evidence, and still fail closed if both probes fail.
- Extended the harmless wrapper smoke assertion to require a recognized
  physical-memory source. A bounded copied-`cmd.exe` probe exercised the
  fallback path with `GlobalMemoryStatusEx`, recorded 68,438,708,224 bytes,
  exited normally, and proved the child PID absent after cleanup.
- Verification at `2026-08-11T00:29:38-04:00`: PowerShell parsing, the full
  bounded smoke, Cargo formatting, the LFM2-VL example (27/27), and the
  locked/offline core/transformer/VLM suite (transformer 56, generation 5,
  NMS 8, VLM 29, plus core integration/doc tests) passed with bounded build
  concurrency. No model process was launched.
- A PS5.1 replay initially exposed pre-existing C# `nameof`, modern SHA-256
  helpers, `ProcessStartInfo.ArgumentList`, and `Process.Kill(bool)` usage.
  These compatibility paths are now framework-safe; PS5.1 and PS7 smoke runs
  both pass.

## 2026-08-11 Native resource/PID admission preflight

- Added `scripts/lfm2-vl/preflight.ps1` as a read-only Windows admission census
  separate from the bounded child launcher. It records Git/worktree identity,
  CIM or `GlobalMemoryStatusEx` physical memory, commit counters, repository
  drive space, optional NVIDIA state, and matching llama/Python/build-tool
  processes with parent identity and memory fields. Command lines and secrets
  are deliberately omitted; an unusable linked-worktree Git result is retained
  as data rather than treated as a runtime failure.
- Added `test-preflight.ps1` to prove JSON schema, redaction fields, atomic
  output, overwrite refusal, and explicit replacement under both PowerShell
  5.1 and PowerShell 7. The current census found no `llama*` process and
  returned `review`; no model or large worker was launched.
- Hardened native stderr capture for the linked-worktree Git diagnostic and
  widened commit-counter conversion to `UInt64` after a real >2 GiB overflow
  exposed the PowerShell `Math.Max` overload trap. The current restricted host
  uses `GlobalMemoryStatusEx` for physical RAM and records commit counters;
  `Win32_Process` parent details remain explicitly unavailable when CIM access
  is denied.
- Native Windows verification from `2026-08-11T00:57:29.9555922-04:00` to
  `00:57:50.5885410-04:00` passed the affected core/transformer/VLM test suite
  and the LFM2-VL example (27/27), with no model process resident.
- The release `lfm2-vl.exe` build passed from `2026-08-11T01:06:18.7519929-04:00`
  to `01:11:36.6534217-04:00`; the 10,224,128-byte executable hashes to
  `fb7a56cfbc4d3cf7dc4b23634cf8f6ee1b0e4a902ec3709d2eb1957815919ff7`. A
  bounded no-model `--help` identity run then exited 0 with Job Object
  assignment-before-resume and exact PID absence. No production input or model
  was loaded.
- Extended the preflight smoke contract to require stable JSON arrays for
  tracked/llama processes, probe errors, and GPU inventories, preventing a
  one-item PowerShell serialization shape change from breaking report
  consumers.
- Tightened admission semantics so an unavailable committed-memory counter
  now returns `blocked` rather than `review`; owner approval cannot override a
  missing safety measurement.
- Changed the census to derive the complete `llama_processes` inventory before
  truncating the general process list to 64 records, so a low-memory model
  server cannot be hidden by compiler/Python fan-out.
- This closes the reusable P1-A implementation slice but not owner approval,
  the pinned Python environment, or official 450M numerical parity.

## 2026-08-10 Bounded Native Production-Trace Surface

- Added explicit native `--trace-output <external-dir>` support to the LFM2-VL example. The lane requires `--cpu`, explicit/implicit F32, one image, and one non-tiled crop; it keeps ordinary generation unchanged and performs a separate cache replay so decode tensors align with the Python oracle's first cached input and fixed step count.
- Added public trace-returning model APIs for vision/projector stages, merged text embeddings, prefill hidden/logit tensors, and cached decode tensors. Ordinary `encode_images`, `prefill`, and `decode` behavior remains unchanged at the contract boundary.
- Added an external-only safetensors bundle writer with input/image tensors, stage inventories, SHA-256 metadata, atomic staging/publish, and an explicit no-weights contract. The tiny native fixture test writes and reloads the bundle successfully.
- Added `tools/lfm2_vl/reference/compare_traces.py`, which validates the trace schema/mode, matching metadata/manifest contract, no-weights claim, both bundle hashes/inventories, and required tensors one pair at a time with exact integer inputs and recorded CPU-F32 tolerances. No production trace or numerical comparison was claimed because the pinned owner-managed Torch/Transformers environment remains unavailable on native Windows.
- Added comparator regression coverage to the reference harness and extended the local-build ignore contract with `/target-native/` after the publication gate caught Cargo runtime markers. The manifest now passes at 84 total paths (9 fork-origin modifications, 75 mod-owned additions).
- Added a no-heavy-import pin guard for production loading: Python/package versions and the Transformers VCS commit must match `requirements-reference.txt` before a production model/config import; the available Windows Torch/Transformers environment is rejected as unpinned.
- The live production-metadata guard probe returned exit 2 with the exact mismatch list and left its external output path absent, proving the refusal occurs before model/config loading.
- Tightened the NR-5B runbook to require the existing Job Object wrapper around each inference process, with the native executable built before wrapping and `cargo run` excluded from the bounded model step to keep compiler memory out of the OOM ceiling.

Verification for this slice: native LFM2-VL example tests 27/27, native example strict Clippy, `cargo fmt --all`, summary-bank validation, Python compile/CLI guards, the tiny trace writer/reload test, and the dependency-free reference harness 10 passed/4 skipped under the pin guard. The pinned production runtime remains owner-managed and unavailable for an official trace; no model process was launched.

## 2026-08-10 Repository Integrity Slice

- Replaced the feature-off LFM2 flash-attention `unimplemented!()` panic with an actionable Candle error and added a feature-off regression.
- Replaced the 57 KB current-status document and 40 KB completed bootstrap entry point with compact live documents; retained all detailed evidence in this history file and `history/BOOTSTRAP_AND_PHASE_GUIDE.md`.
- Added an active-only backlog with What/Why/When/Where/How/Done-when/Verification contracts, and updated the parity/failure documents to route current versus historical evidence without duplication.
- Added the missing `lfm2-vl` example README from the actual implemented CLI contract, including native/split/GGUF modes, deterministic JSON, dtype/device rules, Q8 restrictions, input bounds, and memory safety.
- Added `summary_bank.json` plus a strict PowerShell verifier. The default seven-file orientation route is 89.4 KiB; all 12 focused groups are below the 256 KiB ceiling; excluded secret/model/build/runtime paths, missing files, wildcards, duplicate members, archived defaults, excess fan-out, and path escapes fail closed.
- Added an offline Bash mod-manifest verifier and wired it into the baseline gate. It proves the current 81-path baseline delta is exactly 9 fork-origin modifications plus 72 mod-owned additions and rejects local secret/model/build/runtime paths.
- Recorded the WSL-owned `.git` file/detached-worktree topology as F-0009. Exact WSL Git evidence proves the Windows edit tree and feature branch share checkpoint `c9b60f0b906fa8fe70423295e2e1164648a8fa53`; Git mutation remains owner-run in an intentional WSL branch/worktree.
- Production-surface search found no remaining TODO/FIXME/unimplemented path. The remaining LFM2 `into_config` panic is the documented legacy infallible compatibility API; the other panic is test-only. Large-file seams were ranked in `TODO.md` and deliberately deferred until the production parity gate supplies a change-driven boundary.

Verification for the uncommitted integrity slice:

- `cargo test --locked --offline -p candle-transformers lfm2 -- --nocapture`: 33/33 passed, including the new controlled feature-off error.
- `cargo test --locked --offline -p candle-examples --example lfm2-vl`: 26/26 passed.
- `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm`: passed all library, integration, and doc-test lanes; transformer 54/54, generation 5/5, NMS 8/8, VLM 29/29, and core suites green.
- Strict scoped Clippy passed for core/transformer/VLM libraries and the LFM2-VL example with `-D warnings` plus the five documented Rust 1.97 compatibility allowances.
- `scripts/lfm2-vl/verify-baseline.sh` passed again on the consolidated final tree from `2026-08-10T20:32:51Z` to `2026-08-10T20:33:07Z`, including formatting, all required locked/offline checks, both diff gates, and the new exact manifest gate; ignored verifier-only Cargo.lock SHA-256 `7292957b78b688fe2d8d0f61ba5987b92638d6138a0faa9a13db014d09b06a26`.
- `test-bounded-oracle.ps1` first stopped at sandbox-denied CIM access and retained its safe temp evidence; the exact elevated rerun passed all harmless process-tree cases, and the failed-run temp directory was path-checked and removed. No model was loaded.
- PowerShell parsing, Bash parsing, Python compileall, all scoped JSON parsing, both dependency-free checkpoint config inspections, Markdown relative-link validation, summary-bank validation, and `lfm2-vl --help` passed.
- The prior pinned Python pytest environment is no longer present, and system Python has no `pytest`; the 23-test reference suite was truthfully skipped without installing or downloading dependencies. No Python source changed in this slice.

## Archived status snapshot

# LFM2.5-VL Status

## Baseline

- Upstream: Hugging Face Candle
- Base version: 0.11.0
- Baseline commit: `31f35b147389700ed2a178ee66a91c3cc25cc80d`
- Working branch: `feat/lfm2-vl-mmproj`
- Bootstrap checkpoint: `4a6b30a124abb32b4b275ea8c343ce7ef3ac8be7`
- Source-lock checkpoint: `f007daec10e5751e5899676a7c58098183ec1256`
- Reference-harness checkpoint: `a9594101c97589f6deabe7a2dddaaffeb5471a94`
- Phase 1 checkpoint: `f660b8e3f2b4560f133356864e012be83f29d9c0`
- Phase 2 checkpoint: `74e109aec5f9801cfead3eeb27fe3f93ac646b84`
- Phase 3 checkpoint: `37264b49cf74d0cf7697317eda0183f084db6ff8`
- Phase 4 checkpoint: `8d1bbe471404848730685c98e7dd56b13a457eb4`
- Phase 5 checkpoint: `1535a0a5fef09f243811b83553b9c75baad78ee2`
- Phase 6 checkpoint: `dc6321cde3a9b8a019c1f0fd82780d90afa046df`
- Phase 7 checkpoint: `1a9cf291ba9a1bbac1de83029f9d8f057aca00b5`
- Tags: `lfm2-vl-baseline-candle-0.11.0`, `lfm2-vl-phase-0-bootstrap`, `lfm2-vl-phase-0-reference`, `lfm2-vl-phase-1-text`, `lfm2-vl-phase-2-siglip2`, `lfm2-vl-phase-3-native-composite`, `lfm2-vl-phase-4-native-e2e`, `lfm2-vl-phase-5-hybrid`, `lfm2-vl-phase-6-gguf`, `lfm2-vl-phase-7-q8`

## Current Phase

- Phase: Post-Phase 7 Stabilization — Bounded Oracle Complete; Official 450M CPU-F32 Next
- Task: Publish the locally verified NR-4/NR-5A checkpoint for review, then execute official 450M native CPU-F32 component parity
- Scope: deterministic native/split/direct inference evidence, immutable llama.cpp bundle identity, suspended Job Object containment, and local-only verification; no new model execution, hosted verification, GitHub Actions, PR, or secret inspection in NR-5A
- Status: The runner implementation, exact file-level native/split/direct provenance, GGUF EOS metadata, 26/26 focused example tests, 32/32 focused transformer/LFM2 tests, full core/transformer/VLM tests, strict scoped Clippy, full baseline, exact mod/fork classification, local same-artifact decoded output, and the harmless bounded-oracle process-tree smoke suite are green. The exact pinned llama.cpp b10335 owner build passes a bounded no-model identity probe. Official-base payload parity remains unclaimed. The designated independent NR-4 worker could not start because its Codex agent loop died; the manager audit closed the direct-provenance coverage gap, but no independent NR-4 verdict is claimed.

## Source-Lock Results

- Transformers: `fd12552d770f745fdbe41031ff4daa688f5ed57e`
- LiquidAI 450M: `fc6221ca597f3315e4f82fc2df606783267b34ba`
- LiquidAI 1.6B: `919fde3d022e3f90a4716006f993938ee8c2eb97`
- mistral.rs: `8010b6a0578e416120b590ed72fd46ed5f24ee85`
- llama.cpp: `74ce15741b420b8d6f12e720398458b576c51c2c`
- MLX-VLM: `ffd7aeff0bd213c31534a969e0003d49451eef39`
- Transformers.js: `353007be131c2e44d16d46ba49b9a56f2955dfd8`
- Official safetensors metadata: 349 tensors for 450M and 589 for 1.6B; header-only Range reads; zero tensor payload bytes
- Official 450M MMProj GGUF: `166cd80bbe157dc86d65f964eb8cc6a2cede62ca`; F16 and Q8_0 headers each 12,736 bytes, 32 metadata records, 201 tensors, zero retained tensor payload bytes
- Production weight payloads or complete GGUF files downloaded by this project: none. NR-4 downloaded only the pinned official 450M `tokenizer.json`; the complete GGUF files under `C:\llamacpp` pre-existed this worktree.

## Source-Lock Verification

- Date: 2026-08-09 23:11 EDT (`2026-08-10T03:11:06Z` to `2026-08-10T03:11:09Z`)
- Environment: fresh detached Linux-home worktree `/home/workbench/code/candle-lfm2-vl-source-lock-verify`; WSL2 `NVIDIA-Workbench`; CPU-only lane
- Verification HEAD: `4a6b30a124abb32b4b275ea8c343ce7ef3ac8be7` with exactly the six source-lock paths staged
- Command: from `/tmp`, with the existing Linux build cache selected through `CARGO_TARGET_DIR`, `bash /home/workbench/code/candle-lfm2-vl-source-lock-verify/scripts/lfm2-vl/verify-baseline.sh`
- Results: passed `cargo fmt --all -- --check`; locked/offline checks for `candle-core`, `candle-nn`, `candle-transformers`, `lfm2`, and `quantized-lfm2`; staged and unstaged diff checks
- JSON: PowerShell semantic validation and Linux `python3 -m json.tool` passed
- Local-only lockfile SHA-256: `4e059ffe6035520ca6553303932173eba562f4985f82931a90129eea9849ce54`
- Retained log: `artifacts/verification/source-lock/baseline-final.log`; SHA-256 `563a6c97ebf416a7f85ba77296cdc73464b79a73d09238f9dc521d197d94eb6a`

## Reference Harness Verification

- Date: 2026-08-09 23:53–23:58 EDT
- Environment: detached Linux-home worktree `/home/workbench/code/candle-lfm2-vl-reference-verify`; WSL2 `NVIDIA-Workbench`; Python 3.10.12 virtual environment; CPU-only
- Direct pins: Torch `2.8.0+cpu`, safetensors `0.8.0`, Transformers `5.15.0.dev0` from `fd12552d770f745fdbe41031ff4daa688f5ed57e`, huggingface-hub `1.5.0`, tokenizers `0.22.2`, regex `2025.10.22`, Pillow `11.3.0`, pytest `8.4.1`
- Dependency lock: `requirements-reference.txt` contains the complete resolved environment and matches `python -m pip freeze --all` exactly after comments and index directives are removed
- Python tests: `.venv/bin/python -m pytest -q tools/lfm2_vl/reference/test_reference_tools.py` passed, 9 tests in 12.23 seconds
- Config-only proof: both CLIs passed under bare `/usr/bin/python3` with user packages disabled; the inspector also normalized the real pinned 450M `config.json` and `processor_config.json` without downloading weights
- Fixture proof: two independent seed-1234 exports were byte-identical; 87 tensors; raw source-image SHA-256 `08359b108fa567f5dcf319fa3434da6abbc1d595f426372666447f09cc5a87dc`
- Fixture files: `tensors.safetensors` 61,072 bytes, SHA-256 `d4ccbd62ebd8afdecb6207fe341a0880e74c5dda8deea680a08366ece4ec96c3`; `metadata.json` 2,422 bytes, SHA-256 `3add6fa29206fe2b404f3e0959d3c51d69046eacab3f1ebb19dac43964cb0199`; `manifest.json` 8,485 bytes, SHA-256 `c5461dadb0edfd920b20f308650c59676977110a1cc2f199e317dea7d75bdd7b`
- Fixture coverage: official class construction, padded packed patches, exact resized positions, both vision encoder layers, post-LN, factor-2 pixel unshuffle, optional projector LayerNorm, both projector linears, image-placeholder replacement, multimodal prefill logits, and three cached decode steps
- Rust baseline: locked/offline CPU verification passed from `2026-08-10T03:53:09Z` to `2026-08-10T03:53:12Z`, including formatting, core crates, dense LFM2, quantized LFM2, and staged/unstaged diff checks
- Retained logs: `artifacts/verification/reference-harness/python-final.log`, SHA-256 `fb46403e3315b49dcfb424b07fc062f0b2366f45ec627aa1bdd64b006bcf2c93`; `artifacts/verification/reference-harness/baseline-final.log`, SHA-256 `b08863fe6c0e6a33d86812e8d95d601e51654bcea65d4f51f6aefadb59e1d3d8`

## Text Compatibility Verification

- Date: 2026-08-10 00:31–00:32 EDT
- Environment: detached Linux-home worktree `/home/workbench/code/candle-lfm2-vl-text-verify`; WSL2 `NVIDIA-Workbench`; CPU-only, locked, offline lane; staged Phase 1 candidate based on `a9594101c97589f6deabe7a2dddaaffeb5471a94`
- Implementation scope: config aliases and normalization, checked `try_into_config` plus the preserved `into_config` API, standalone/nested dense roots, tied/explicit output heads, dense hidden/logit APIs, quantized embedding-driven forwarding, and cache clearing
- Focused command: `cargo test --locked --offline -p candle-transformers lfm2 -- --nocapture` passed all 5 focused tests plus filtered integration binaries
- Focused proof: official 450M/1.6B effective FFN widths, legacy aliases/fallback/precedence, standalone and nested roots, explicit and tied heads, dense token-ID versus embedding forwarding, committed-fixture merged prefill parity, three cached decode steps, cache-reset determinism, and quantized embedding-driven equivalence
- Maximum absolute errors: token embeddings `0`; token-ID versus embedding-driven output `0`; prefill hidden states `2.38418579e-7`; prefill logits `2.98023224e-8`; cached decode steps `1.86264515e-8`, `2.98023224e-8`, and `1.49011612e-8`; reset prefill hidden states `2.38418579e-7`; reset decode `1.86264515e-8`
- Focused log: `artifacts/verification/text-compatibility/focused-tests.log`; SHA-256 `022e7e7fed20f0b255424d04334108c419b9aee49e722132a6563dff4b67d034`
- Broader library command: `cargo test --locked --offline -p candle-transformers --lib` passed all 18 tests; retained log `artifacts/verification/text-compatibility/candle-transformers-lib.log`; SHA-256 `cc8faae1c192569ba3952e14e9bbcbc2a5ad3a24132e0cf20424eb12b0606db3`
- Full baseline: `scripts/lfm2-vl/verify-baseline.sh` passed from `2026-08-10T04:32:23Z` to `2026-08-10T04:32:51Z`, including formatting, `candle-core`, `candle-nn`, `candle-transformers`, the `lfm2` and `quantized-lfm2` examples, and staged/unstaged diff checks
- Baseline log: `artifacts/verification/text-compatibility/baseline-final.log`; SHA-256 `c72eccd8b77689878689f7e720c46a040c26f3cee8060b17727392f392862f46`
- Local-only lockfile SHA-256: `4e059ffe6035520ca6553303932173eba562f4985f82931a90129eea9849ce54`; no production weights or GGUF files were downloaded

## SigLIP2 NaFlex Verification

- Environment: manager Linux-home WSL2 `NVIDIA-Workbench`; CPU-only F32 lane
- Focused command: `cargo test --locked --offline -p candle-transformers siglip2 -- --nocapture`
- Result: 7/7 focused tests passed
- Broader library command: `cargo test --locked --offline -p candle-transformers --lib`; 25 passed, 0 failed
- Broader library log: `artifacts/verification/siglip2/candle-transformers-lib.log`; SHA-256 `b4c91d4bd6a0c1850a66d9cc27d61776b5ec96c152783e6c13f23a0cfcdf5197`
- Focused log: `artifacts/verification/siglip2/focused-tests.log`; SHA-256 `d09ec6bdf1d110711f347b89bba353eeb8ebb6172e8a45d19d3edd1aeb254645`
- Full baseline: passed from `2026-08-10T05:14:56Z` to `2026-08-10T05:15:08Z`, including `cargo fmt`, `candle-core`, `candle-nn`, `candle-transformers`, `lfm2`, `quantized-lfm2`, and both diff checks
- Full baseline log: `artifacts/verification/siglip2/baseline-final.log`; SHA-256 `727e0d8a029f121a7225d3d35a53addd480791323b6e0c501576408cc6460d52`
- Phase 2 checkpoint/tag: complete at commit `74e109aec5f9801cfead3eeb27fe3f93ac646b84`, annotated tag `lfm2-vl-phase-2-siglip2`
- Gate: positional max absolute error `<=2e-5`; vision cosine similarity `>=0.99999`
- Stage evidence: patch projection max abs `5.960464478e-8`, cosine `0.999999940`; resized positions `2.980232239e-8`, cosine `0.999999940`; embedding sum `1.192092896e-7`, cosine `1.000000119`; encoder layer 0 `4.768371582e-7`, cosine `0.999999881`; encoder layer 1 `1.192092896e-6`, cosine `0.999999881`
- Final evidence: returned post-LN `7.152557373e-7`, cosine `1.000000119`; post-LN hook matched the same result; padding-key isolation max abs `0`, cosine `1`
- Proven behavior: packed patch projection with bias, CPU F32 separable antialiased positional interpolation and per-shape cache, bidirectional key masking, F32 score/softmax with original-dtype value matmul, configured encoder activation, post-LN, checked malformed-input handling, and controlled exclusion of the vision pooling head
- Production weights or GGUF files downloaded: none

## Phase 3 Verification

- Phase 2 checkpoint: complete at commit `74e109aec5f9801cfead3eeb27fe3f93ac646b84`, annotated tag `lfm2-vl-phase-2-siglip2`
- Implementation proven in scope: dynamic top-level config, factor-N official pixel-unshuffle, optional projector LayerNorm, linear/GELU/linear projection, crop unpadding/ranges/order, strict one-span-per-image exact-length merge, multimodal prefill, ordinary cached decode, cache reset, and `EncodedImages`
- Focused Phase 3 gate: 11/11 passed; retained log `artifacts/verification/native-composite/focused-tests.log`; SHA-256 `7d727e1b8558f1f242ce940c8af36d44a3e292f4ffa023d1ff124ccf2cc13638`
- Maximum absolute errors: projector stages `<=5.960464478e-8`; encoded and merged embeddings `<=6.519258022e-9`; prefill logits `<=4.470348358e-8`; cached decode `<=2.980232239e-8`
- SigLIP2 repeated-crop regression: 8/8 passed; retained log `artifacts/verification/native-composite/siglip2-regression.log`; SHA-256 `5684568b060c6338f3e5d8bc94361d37bc64ddf84584ad4a5e05915acc275f38`
- Runtime defect resolved: batched SigLIP2 attention received a non-contiguous transposed left-hand operand and failed with `MatMulUnexpectedStriding`; `split_heads` now materializes a contiguous tensor, protected by the repeated-crop regression
- `candle-transformers` library gate: 37/37 passed; retained log `artifacts/verification/native-composite/candle-transformers-lib.log`; SHA-256 `0f36d6a8d54f77abfe9c5031075b7174cff83859315d0997f60a1a399f475497`
- Full locked/offline CPU baseline: passed `2026-08-10T05:48:07Z`–`2026-08-10T05:48:10Z` against pre-Phase-3-checkpoint HEAD `74e109aec5f9801cfead3eeb27fe3f93ac646b84`; retained log `artifacts/verification/native-composite/baseline-final.log`; SHA-256 `47d984dd3afe7b92b6a72bcdb93e7d9da99bd8673e5c1067b8f1fac7ed2b8b45`
- Cargo.lock SHA-256: `4e059ffe6035520ca6553303932173eba562f4985f82931a90129eea9849ce54`
- Phase 3 checkpoint/tag: complete at commit `37264b49cf74d0cf7697317eda0183f084db6ff8`, annotated tag `lfm2-vl-phase-3-native-composite`
- Not claimed: production-checkpoint parity, CUDA, GGUF, raw-image preprocessing, tokenizer/chat template, or CLI support

## Phase 4 Verification

- Phase 3 checkpoint/tag: complete at commit `37264b49cf74d0cf7697317eda0183f084db6ff8`, annotated tag `lfm2-vl-phase-3-native-composite`
- Implementation proven in scope: parsed processor JSON, `explicit > processor JSON > GGUF metadata > model config > defaults` precedence, fixed padding including explicit `max_num_patches`, RGB/grayscale/RGBA conversion, checked smart resize and tile selection, row-major crops, optional thumbnail, TorchVision-compatible byte resize, normalization, patchification, masks/shapes, image/crop metadata, tokenizer-resolved special tokens, sentinel preservation, exact per-crop spans, multiple images, context checks, and controlled invalid-input errors
- Rust processor/prompt gate: 24/24 passed; retained log `artifacts/verification/processor-prompt/candle-vlm-tests.log`; SHA-256 `ddf2b1b311ccd849a9491342bb1c5a82b5c528fac3bde826e6cebd6ffcc66702`
- Processor fixture: all 12 required cases passed; integer masks, spatial shapes, image grids/sizes, crop ranges/order/kinds, and prompt IDs/spans were exact; worst pixel-value maximum absolute error `1.192092896e-7`, cosine similarity `1.0`
- Direct resize regression: the complete 7×5 RGB to 8×4 byte output matches pinned TorchVision in all 96 channel values; boundary cases and unrepresentable allocation requests are also covered
- Real-dimension gate: all 10 pinned cases assert smart dimensions, large-image decision, selected grid, tile canvas, and whole/tile/thumbnail order
- Fixture reproduction: a fresh pinned-oracle export is byte-identical to the checked-in fixture. Manifest SHA-256 `2fb787e378f5fd1ddfa147913aadccd07add9a1045b8bb0f693ca2c2f564959c`; metadata `aca7f4d5e5e4ef0e4872adeb227b56cf3960d87b353c40162af97660783f2327`; tensors `a25932fc57f3e78f48a1a8f558216521c7ae3e8659fcf0a389cd0a4ebe0ab3f6`
- Fixture logs: regeneration SHA-256 `fbb7a0bbb247d29f8bd8725d8b48cd971ed1a3768a2dacb75300b19f3696b955`; checked-in/regenerated hash comparison `84aa570f6da7995977e424ae8d61491ec07cdfbdad0af7847d77604d74a492eb`
- Pinned Python reference tests: 9/9 passed in 11.83 seconds; retained log SHA-256 `00f0fac4bd730862e95945ef357d402ee88473b61fce0fff6b6614930eb615ee`
- `candle-transformers` regression: 37/37 passed, including exact encoded image/crop range-union validation; retained log SHA-256 `78fa7ede014c72ca5d7defd6833c8152be2e3b0455d635ad79b122788452b560`
- Independent worker re-audit: five actionable findings were resolved and the initially reported resize mismatch was withdrawn after exact reproduction showed it used no matching source/coordinate convention
- Full locked/offline CPU baseline: passed `2026-08-10T08:35:14Z`–`2026-08-10T08:35:25Z` against pre-Phase-4-checkpoint HEAD `37264b49cf74d0cf7697317eda0183f084db6ff8` with exactly the Phase 4 candidate staged; retained log `artifacts/verification/processor-prompt/baseline-final.log`; SHA-256 `fb16481302c9bdf15f4b04df0250e45bf8c9a2126b92b09a787f5360cc3a3140`
- Verifier-only Cargo.lock SHA-256 after adding `candle-vlm`: `a4f4379f73d38db1a148f96538e6b868d1ef148a8417069807bae451c9766fb4`
- Phase 4 checkpoint/tag: complete at commit `8d1bbe471404848730685c98e7dd56b13a457eb4`, annotated tag `lfm2-vl-phase-4-native-e2e`
- Not claimed: production-checkpoint numerical parity, GGUF/mmproj loading, CUDA, generated-caption parity, or CLI support

## Phase 5 Verification

- Phase 4 checkpoint/tag: complete at commit `8d1bbe471404848730685c98e7dd56b13a457eb4`, annotated tag `lfm2-vl-phase-4-native-e2e`
- Split artifact contract: deterministic `mmproj.safetensors`, versioned `mmproj.json`, and canonical `processor_config.json`; exact config-derived inventory; immutable source model/revision; SHA-256 coverage; atomic per-file writes; overwrite refusal; no production weights
- Loader contract: manifest, processor, architecture, text width/layer count, vision layer inventory, patch/factor, tokenizer image ID, tensor names/shapes/dtypes/byte counts, header size, tensor count, offsets, overlaps, gaps, and payload coverage are checked before tensor construction
- File identity and allocation: the weights file is opened and buffered once; the same bytes are hashed, inspected, and consumed by `VarBuilder`; the maximum allocation is derived with checked arithmetic from the validated manifest payload plus the bounded header and prefix
- Quantized path: deterministic real GGUF bytes are written from the committed tiny text tensors, hash-pinned as `8fbd510aeea4715547c57975a7adcb91c148a8bc5e8d869d9617b69af6a006b1`, parsed through `gguf_file::Content::read`, and loaded through `ModelWeights::from_gguf`; block-aligned matrices use Q8_0 and small unalignable tensors remain F32
- Numerical evidence: split versus unified image features max abs `0`; quantized hybrid prefill logits max abs `4.457309842e-5`; cached decode steps `2.650916576e-5`, `2.175569534e-5`, and `1.309439540e-5`; cache reset max abs `0`
- Python reference/exporter suite: 19/19 passed from `2026-08-10T10:01:59Z` to `2026-08-10T10:02:12Z`; retained log `artifacts/verification/hybrid-mmproj/python-final.log`; SHA-256 `96e17862334d3fc7877596cafb3daa743c58904dcca11a8b7e205138d40dab85`
- `candle-transformers`: 42/42 library tests plus 5 generation and 8 NMS integration tests passed from `2026-08-10T10:02:23Z` to `2026-08-10T10:02:26Z`; retained log `artifacts/verification/hybrid-mmproj/candle-transformers-tests.log`; SHA-256 `aba483c8bc2c01b4fd6ecc6c511dfc93831280933596b0ffad9660a3bd22b529`
- `candle-vlm` and example: 25/25 tests and `cargo check -p candle-examples --example lfm2-vl` passed from `2026-08-10T10:02:39Z` to `2026-08-10T10:02:48Z`; retained log `artifacts/verification/hybrid-mmproj/vlm-example-final.log`; SHA-256 `b431fa113f047ec0981f93e9a3ce581dc3ac9638b0185f4b57fa81aab0780eb7`
- Clippy: transformer, VLM, and example gates passed with only the recorded pre-existing newer-Clippy allowances; retained log `artifacts/verification/hybrid-mmproj/clippy-final.log`; SHA-256 `d2e79ade9bab2e9115a4ce526c1ed16f72622f3230f98939132c5e82124752d6`
- Distinct-device lane: source-complete CUDA-vision/CPU-text test verifies that raw packed inputs remain caller-owned, projected features stay on the vision device until merge, logits return on the text device, and prefill agrees within `1e-4`; local execution was skipped at the `cudarc` build because `nvcc` is absent despite an RTX 4090 driver at compute capability 8.9; retained log `artifacts/verification/hybrid-mmproj/cuda-distinct-device-skipped.log`; SHA-256 `6c16f84a925c9bb2d856b18919cc9fae45a69b38bcf7d4db65b44396f011eb97`
- Independent worker re-audit: all nine implementation findings are resolved; the worker confirmed no code blocker remains and classified the CUDA result as an environment-owned evidence gap
- Full locked/offline staged CPU baseline: passed `2026-08-10T10:07:11Z`–`2026-08-10T10:07:19Z` against pre-Phase-5-checkpoint HEAD `8d1bbe471404848730685c98e7dd56b13a457eb4` with exactly the Phase 5 candidate staged; retained log `artifacts/verification/hybrid-mmproj/baseline-final.log`; SHA-256 `594932158f4a99702cedd47ced1fe0ffd8e4aa18835346e65a0f9003963bc369`
- Verifier-only Cargo.lock SHA-256: `acd9419056b786da820b5120db8e78be06902721689c39b55f29445abdddaffc`
- Phase 5 checkpoint/tag: complete at commit `1535a0a5fef09f243811b83553b9c75baad78ee2`, annotated tag `lfm2-vl-phase-5-hybrid`
- Not claimed at Phase 5: production-checkpoint numerical parity, production GGUF numerical parity, direct GGUF mmproj compatibility, executed CUDA parity, generated-caption parity, or quantized vision execution

## Phase 6 Verification

- Phase 5 checkpoint/tag: complete at commit `1535a0a5fef09f243811b83553b9c75baad78ee2`, annotated tag `lfm2-vl-phase-5-hybrid`
- Official header evidence: `LiquidAI/LFM2.5-VL-450M-GGUF@166cd80bbe157dc86d65f964eb8cc6a2cede62ca`; exact range `bytes=0-12735`; header end 12,708; aligned tensor-data offset 12,736; 32 metadata records; 201 tensors; tensor-name SHA-256 `45e3f6cf0b51dc9f5e458b8af3375d368cc59daff70b79e2938c7490a94df828`; zero retained payload bytes
- Official dtype evidence: F16 file 75 F16 plus 126 F32 tensors, prefix SHA-256 `338099d49dd803963c9496cfbba56ab46a425ca7895c5edf59010337ae4436ac`; Q8_0 file 74 Q8_0 plus 127 F32 tensors, prefix SHA-256 `7a4f0f1e168d52b70a03f2773f0f20b9f65d1692f8e973aa0cf9ecee25e43d1c`
- Loader contract: one stable handle; required `clip/mmproj/lfm2` metadata; exact config-derived 201-tensor production inventory; paired optional input LayerNorm/projector biases; supported target dtypes F32/F16/BF16; no Phase 7 quantized operator
- Security boundary: caller-specific GGUF limits apply before allocation (16,384 tensor, metadata, and array records; 1 MiB strings; 16 MiB aligned header), followed by checked 8 GiB file, retained-dense, and conservative peak-allocation bounds plus alignment/offset/overlap/truncation validation
- Orientation: official headers prove every non-patch matrix is already in Candle `[out,in]`; only patch `[V,3,P,P]` is converted with `permute(0,2,3,1)`, contiguous, and reshape to `[V,3P²]`
- Processor/prompt boundary: absent GGUF tiling keys retain pinned official architecture defaults (2–10 tiles, thumbnail, 512 tile size, 64–256 image tokens, effective 1,024 packed patches); direct GGUF uses image markers and resolves image token ID through the tokenizer
- Deterministic dense MMProj GGUF SHA-256: `7361b57e6d9dbf2d7809d4f446944fdc7325b368e4444fee2bc3497376695256`
- Numerical evidence: dense direct/native image features max abs `0`; Q8_0-dequantized/dense image features `8.463021368e-5`; direct prefill `4.457309842e-5`; cached decode `2.650916576e-5`, `2.175569534e-5`, and `1.309439540e-5`; cache reset `0`
- Full Python reference suite: 23/23 passed `2026-08-10T11:46:49Z`–`2026-08-10T11:47:03Z`; retained log `artifacts/verification/gguf-mmproj/python-final.log`; SHA-256 `508b999476bf3dac595479f29d41f3831698c23395ab68f02f17c43c537ae998`
- Full Rust gate: `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm` passed `2026-08-10T11:43:47Z`–`2026-08-10T11:44:06Z`; this includes 21/21 core library tests, all core integration/doc tests, 47/47 transformer library tests, 5/5 generation, 8/8 NMS, and 26/26 VLM tests; retained log `artifacts/verification/gguf-mmproj/rust-tests-final.log`; SHA-256 `e8aa97169506331362d5a0446de9d5d8837f78e9963fca4636f87fd9a277b9ec`
- Strict scoped Clippy: core/transformer/VLM libraries and the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances (`useless_borrows_in_formatting`, `manual_filter`, `manual_is_multiple_of`, `needless_range_loop`, `manual_contains`); library log SHA-256 `4c994e3ab472ac4b39abac4750304ca1c74da31581d65c3cdf8530d114f5adc6`; example log SHA-256 `96ff6e913ed4421d0e5111f4311c605409b5b978250ef0cb2eb21ac2dbc50c4d`
- Full locked/offline staged CPU baseline: passed `2026-08-10T11:51:12Z`–`2026-08-10T11:51:24Z` against pre-Phase-6-checkpoint HEAD `1535a0a5fef09f243811b83553b9c75baad78ee2` with exactly the 19 Phase 6 paths staged and no unstaged delta; retained log `artifacts/verification/gguf-mmproj/baseline-final.log`; SHA-256 `1f4c755e4271da48ea7906f4804181e75a5a0b4b61e5e0db37cdc1fd95bdedd3`
- Audit: the initial assigned-worker audit found no P0; processor markers/tokenizer ID, pre-allocation header bounds, transient memory accounting, official lock coverage, range negatives, required `general.type`, and CLI ID compatibility were addressed. The final bounded re-audit found no remaining P0/P1 defect; exact dtype-distribution assertions were added from its only actionable test-polish note.
- Phase 6 checkpoint/tag: complete at commit `dc6321cde3a9b8a019c1f0fd82780d90afa046df`, annotated tag `lfm2-vl-phase-6-gguf`
- Not claimed: production-checkpoint numerical parity, production MMProj payload execution, llama.cpp runtime numerical parity, executed CUDA parity, generated-caption parity, or native quantized vision execution

## Phase 7 Verification

- Phase 6 checkpoint/tag: complete at commit `dc6321cde3a9b8a019c1f0fd82780d90afa046df`, annotated tag `lfm2-vl-phase-6-gguf`
- Operator boundary: `LinearOp` keeps the existing dense `candle_nn::Linear` path and stores native Q8_0 weights directly as `QMatMul::QTensor`; the constructor deliberately bypasses the environment-sensitive eager-dequantization helper; a unit test pattern-matches the retained Q8_0 storage
- Tensor roles: native Q8_0 is accepted only for vision Q/K/V/out, vision MLP up/down, and projector linear 1/2; patch projection, positional embeddings, LayerNorms, and all biases remain dense; dense eligible matrices remain supported for mixed-width checkpoints
- Loader boundary: `from_gguf`/`load_gguf` remain the explicit Phase 6 dense compatibility APIs; `from_gguf_q8`/`load_gguf_q8` require at least one valid Q8_0 linear; `*_auto` selects native Q8 on F32 Q8 artifacts and propagates invalid Q8 role/alignment errors rather than silently dequantizing
- Dtype/device boundary: native Q8 activation dtype is currently F32; automatic F16/BF16 loading uses the dense compatibility path and the CLI prints the selected execution mode plus native-Q8 tensor count; native CUDA execution remains unverified and unclaimed
- Comprehensive two-layer fixture: all 14 eligible attention/MLP/projector matrices are Q8_0; GGUF SHA-256 `241f59dc92c033c9877654261cf538dc107087eab5834920bd4b0e52cbdcc056`; native versus dequantized-Q8 operator max abs `3.734588623e-3`; native versus dense max abs `5.300968885e-3`; cosine `0.999923348`
- Committed hybrid fixture: Q8_0 MMProj GGUF SHA-256 `225241e57bc84c62d097aab6daa9466a75e920dbb858daf4cba4cc18ef8bb3f0`; native-Q8 image-feature max abs `1.533385366e-4`; prefill max abs `1.650899649e-4`; cached decode `7.853843272e-5`, `6.113573909e-5`, and `4.052370787e-5`; cache reset `0`
- Negative coverage: dense-only strict-Q8 request, BF16 strict-Q8 activation, Q4_0, Q8_0 dense roles, Q8_0 patch role, non-block-aligned Q8_0 input width, malformed metadata/inventory/ranges/payload, and cross-artifact pairing mismatches return controlled errors
- Full Python reference suite: 23/23 passed at 2026-08-10 08:40 EDT; retained log `artifacts/verification/q8-mmproj/python-final.log`; SHA-256 `798ecb8a3cdc1cd63b635e249b230b9d536aa55e1b5fddcab632366e3d7cfd24`
- Full Rust gate: `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm` passed 2026-08-10 08:40 EDT; this includes 21/21 core library tests, all core integration/doc tests, 49/49 transformer library tests, 5/5 generation, 8/8 NMS, and 26/26 VLM tests; retained log `artifacts/verification/q8-mmproj/rust-tests-final.log`; SHA-256 `1638e2f86728770a4a46da4fc39d4b5cca9dcd2af165408189a18d7de1e2f68e`
- Strict scoped Clippy: core/transformer/VLM libraries and the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances; library log SHA-256 `efc623c3b62b1114ffbfe3dd08ae83ef03a9d7baf17a24887580fc73451bd910`; example log SHA-256 `c24c4549a12dabcabd8f67e75b4349881b84bd1aa8778a9ed1fbdfb19f598238`
- Full locked/offline staged CPU baseline: passed `2026-08-10T12:49:32Z`–`2026-08-10T12:49:53Z` against pre-Phase-7-checkpoint HEAD `dc6321cde3a9b8a019c1f0fd82780d90afa046df` with exactly the 12 Phase 7 paths staged and no unstaged delta; retained log `artifacts/verification/q8-mmproj/baseline-final.log`; SHA-256 `ff46cc0b23a28050ffe856be2cb81ef7144667977587021f1d3cd221e00ed330`
- Verifier-only Cargo.lock SHA-256: `acd9419056b786da820b5120db8e78be06902721689c39b55f29445abdddaffc`
- Audit: the assigned worker verified that eligible weights remain `QMatMul::QTensor`, dense Phase 6 APIs remain intact, F32 auto-selection propagates validation failures, CLI diagnostics are explicit, the two-layer fixture covers 14 linears, and no P0/P1 defect remains in the initial CPU-F32 scope
- Phase 7 checkpoint/tag: complete at commit `1a9cf291ba9a1bbac1de83029f9d8f057aca00b5`, annotated tag `lfm2-vl-phase-7-q8`
- Not claimed: production-checkpoint numerical parity, production MMProj payload execution, llama.cpp runtime numerical parity, executed native-Q8 CUDA parity, generated-caption parity, or lower-bit native vision execution

## Vision Safety Limits Verification

- Candidate base HEAD: `f14a46a6967c38e84d99c08801234fd98aa2203a`; WSL2 `NVIDIA-Workbench`; CPU-only, locked, offline lane; no network, model payload, hosted runner, commit, tag, push, or PR
- Shared contract: default and hard ceilings are 67,108,864 pixels per source/derived image surface, 16 images, 11 crops per image, 64 total crops, 1,024 patches per crop, and 65,536 projected tokens; configuration can only tighten them
- Pre-allocation order: raw images are checked before RGB conversion/resizing/cropping/patchification; external prompt batches are revalidated before expansion; packed shapes, ranges, resized surfaces, spatial values, masks, projected counts, and vision batch size are checked before MMProj device transfer
- Focused transformer command: `cargo test --locked --offline -p candle-transformers lfm2_vl -- --nocapture`; 27/27 passed
- Focused VLM command: `cargo test --locked --offline -p candle-vlm lfm2_vl -- --nocapture`; 24/24 passed; all existing processor fixture tensors retain maximum absolute error `1.192092896e-7`
- Full Rust command: `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm`; passed 21/21 core library tests plus all core integration/doc tests, 53/53 transformer library tests, 5/5 generation tests, 8/8 NMS tests, and 29/29 VLM tests
- Checks: locked/offline `cargo check` passed for `candle-core`, `candle-nn`, `candle-transformers`, and `candle-vlm`; the `lfm2`, `quantized-lfm2`, and `lfm2-vl` examples all passed
- Strict scoped Clippy: core/transformer/VLM libraries and the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances
- Full baseline: `bash scripts/lfm2-vl/verify-baseline.sh` passed from `2026-08-10T14:11:01Z` to `2026-08-10T14:12:00Z`, including formatting, affected crates, all three examples, and staged/unstaged diff checks; verifier-only Cargo.lock SHA-256 `acd9419056b786da820b5120db8e78be06902721689c39b55f29445abdddaffc`
- Independent re-audit: the assigned GPT-5.6 Luna worker found no remaining P0/P1 or concrete P2; it confirmed hard ceilings, resized-surface coverage, the non-exhaustive pre-release API boundary, full pre-transfer validation, and removal of the merge coverage allocation
- Not claimed: pre-decode image-file header enforcement, production-payload parity, llama.cpp runtime parity, executed CUDA parity, generated-caption parity, or lower-bit native vision execution

## Example Execution Policy Verification

- Candidate base HEAD: `f14a46a6967c38e84d99c08801234fd98aa2203a`; WSL2 `NVIDIA-Workbench`; CPU-only, locked, offline lane; no network, model payload, hosted runner, commit, tag, push, or PR
- Compatibility: both original positional split-MMProj loading and explicit path flags remain accepted; `--processor-config`, `--cpu`, and `--vision-cpu` retain their prior meanings
- Dtype policy: absent `--dtype` remains F32 on CPU and BF16 on CUDA; all canonical and long-form F32/BF16/F16 spellings are covered; diagnostics distinguish requested/defaulted from resolved dtype
- Execution policy: split input resolves dense; direct GGUF auto/dense/Q8 maps to `load_gguf_auto`/`load_gguf`/`load_gguf_q8`; strict Q8 rejects split input and non-F32 activations before any model/tokenizer file is opened
- Focused command: `cargo test --locked --offline -p candle-examples --example lfm2-vl`; 10/10 parser, placement-policy, routing-matrix, pre-I/O, help, and controlled-error tests passed
- Affected check: `cargo check --locked --offline -p candle-examples --example lfm2-vl`; passed
- Strict scoped Clippy: the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances
- Full baseline: `bash scripts/lfm2-vl/verify-baseline.sh` passed from `2026-08-10T14:39:59Z` to `2026-08-10T14:40:33Z`, including formatting, all required library and example checks, and staged/unstaged diff checks; verifier-only Cargo.lock SHA-256 `acd9419056b786da820b5120db8e78be06902721689c39b55f29445abdddaffc`
- Independent final re-audit: the assigned GPT-5.6 Luna worker confirmed requested/defaulted and resolved dtype diagnostics, all six dtype spellings, the tested device policy consumed by `main`, loader routing, and pre-I/O Q8 rejection; no P0/P1/P2 defect remains
- Not claimed: successful production-file loading, production numerical parity, executed CUDA behavior, or llama.cpp runtime parity

## Native Unified Checkpoint Verification

- Candidate base HEAD: `f14a46a6967c38e84d99c08801234fd98aa2203a`; WSL2 `NVIDIA-Workbench`; local-only, locked, offline CPU lane; no network, model payload, hosted runner, commit, tag, push, or PR
- File contract: require exactly one `model.safetensors` or `model.safetensors.index.json`; canonicalize every file under the model directory; bound index/header/file/aggregate sizes, shard/tensor counts, shapes, offsets, overlaps, gaps, and payload coverage before memory mapping
- Model contract: derive the complete expected inventory from normalized configuration; accept the official `model.vision_tower.vision_model` root and committed-fixture direct root; support tied embeddings or explicit `lm_head`; reject missing, unexpected, or shape-incompatible tensors before payload construction
- Pairing contract: require local `config.json`, `processor_config.json`, and `tokenizer.json`; apply explicit processor override precedence; require processor patch/downsample compatibility and exact tokenizer/model image-token ID agreement
- Placement contract: explicit dtype applies to both native components; default dtype resolves independently per text and vision device, and distinct dtype builders are not silently shared
- Focused command: `cargo test --locked --offline -p candle-examples --example lfm2-vl`; 19/19 passed, covering actual tiny single/sharded safetensors, canonical/direct roots, tied/explicit heads, exact official 349/589 inventories, independent component dtypes, wrong index mappings, bad `total_size`, duplicate shard tensors, traversal, missing files, and pairing failures
- Official header contract: bounded pinned Range reads consumed 46,864 and 82,400 header bytes and zero payload bytes; canonical sorted name/BF16/shape SHA-256 values are `08f544b4495804ed842a37acf0936544ec88aa5d947bef8304a47816fee5b1a7` for 450M and `24728d0ed10229e788c5b9baf25e0cc6c92c93b9cdb12ebb252a3c140a861703` for 1.6B; the test also asserts raw FFN 6,656/12,288 normalization to 4,608/8,192
- Full Rust command: `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm`; passed all core library/integration/doc tests, 53/53 transformer library tests, 5/5 generation tests, 8/8 NMS tests, and 29/29 VLM tests
- Strict scoped Clippy: core/transformer/VLM libraries and the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances
- Full baseline: `bash scripts/lfm2-vl/verify-baseline.sh` passed from `2026-08-10T15:42:32Z` to `2026-08-10T15:43:14Z`, including formatting, all required library/example checks, and both diff gates; verifier-only Cargo.lock SHA-256 `7292957b78b688fe2d8d0f61ba5987b92638d6138a0faa9a13db014d09b06a26`
- Launcher note: the first non-login WSL invocation at `2026-08-10T15:29:39Z` stopped before the formatting step because `cargo` was absent from that shell's `PATH`; the corrected login-shell command above is the verification result
- Integrity boundary: checkpoint files are an immutable local snapshot from header inspection through the returned model lifetime, as required by memory-mapped safetensors
- CUDA source boundary: the feature-gated native test covers distinct-device construction/loading only; the earlier hybrid test owns projected-feature transfer and forward coverage. Executed native CUDA inference is not claimed.
- Independent final re-audit: the assigned GPT-5.6 Luna worker confirmed the full official inventory digests, correct raw-to-effective FFN normalization, independent dtype policy, indexed-shard defenses, roots, tied/explicit heads, pairing, pre-payload rejection, CLI routing, mmap precondition, and honest CUDA scope; no P0/P1/P2 finding remains
- Reference-suite note: the ad hoc system-Python discovery command could not import `pytest`, and the previously documented repo `.venv` is not present in this checkout. No dependency was installed; the changed lock JSON was parsed directly and the exact digests are enforced by the green Rust test.
- Not claimed: production-payload construction or numerical parity, generated output, local llama.cpp runtime parity, executed native CUDA inference, or lower-bit native vision execution

## Deterministic Runner and Local llama.cpp Verification

- Candidate base HEAD: `f14a46a6967c38e84d99c08801234fd98aa2203a`; local-only CPU execution; no hosted runner, commit, tag, push, PR, production-weight download, or secret inspection
- Runner contract: `candle-lfm2-vl-inference-v1`; bounded prompt/image/generation inputs; deterministic greedy selection with lower-token-ID tie breaking; finite-logit enforcement; full F32-logit SHA-256 plus top-5 per step; exact expanded prompt, token IDs, image spans, crop metadata, packed tensor shapes, EOS provenance, decoded forms, and two-run cache-reset equality
- Artifact evidence: native, split, and direct loaders provide the exact config, tokenizer, processor, index/shard, manifest, and weight files they consumed. The runner canonicalizes, deduplicates, sizes, and SHA-256 hashes each regular file and rejects directory-only evidence. Input files must remain immutable from loader open through report emission.
- Focused command: `cargo test --locked --offline -p candle-examples --example lfm2-vl`; 26/26 passed. The real hybrid runner regression constructs deterministic text GGUF bytes from the committed tiny tensors, loads the committed split MMProj bundle, processes a generated 8x4 PNG, performs prefill plus three cached decode steps twice, resolves EOS from GGUF metadata, hashes all five consumed files, and serializes one-line JSON. A pure source-list regression asserts exact split, direct-GGUF, bundled-processor deduplication, and explicit-override inputs.
- Focused transformer command: `cargo test --locked --offline -p candle-transformers lfm2 -- --nocapture`; 32/32 focused tests passed with the established deterministic GGUF hashes and numerical tolerances unchanged. Optional `tokenizer.ggml.eos_token_id` parsing and validation are covered.
- Affected check: `cargo check --locked --offline -p candle-examples --example lfm2-vl`; passed in the WSL2 locked/offline lane.
- Full Rust command: `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm`; passed all library, integration, and doc-test lanes with 53/53 transformer library tests, 5/5 generation tests, 8/8 NMS tests, and 29/29 VLM tests.
- Strict scoped Clippy: core/transformer/VLM libraries and the `lfm2-vl` example passed with `-D warnings` plus the five recorded pre-existing Rust 1.97 allowances. The final example pass followed a small `GenerationInputs` grouping fix and the 26/26 test replay.
- Full baseline: `bash scripts/lfm2-vl/verify-baseline.sh` passed from `2026-08-10T19:42:13Z` to `2026-08-10T19:42:46Z`, including formatting, every required library/example check, and both diff gates; verifier-only Cargo.lock SHA-256 `7292957b78b688fe2d8d0f61ba5987b92638d6138a0faa9a13db014d09b06a26`.
- Provenance classification: relative to untouched Candle `31f35b147389700ed2a178ee66a91c3cc25cc80d`, the current 72-path delta is exactly nine fork-origin modifications plus 63 mod-owned additions. There are no unexpected baseline edits and no changed paths absent from `MOD_MANIFEST.md`.
- Independent audit boundary: the designated GPT-5.6 Luna task failed to start with `agent loop died unexpectedly`. No replacement user task was created. The manager's local audit added the missing direct-GGUF source-list regression and found no remaining P0/P1/P2 defect in the NR-4 scope.
- Resource incident: the completed local llama.cpp proof left PID 32000 resident with up to `131,549,319,168` private bytes. PowerShell, exact `taskkill`, Task Manager, and native termination attempts failed, timed out, or were denied. The PID later disappeared, but host performance and memory pressure did not recover sufficiently; an operator restart was required. WER recorded `RADAR_PRE_LEAK_64` and Windows recorded low-virtual-memory events. The legacy b9981 bundle is coherent and Defender/Code Integrity checks found no llama-related block. Exact root cause remains unproven; F-0008 records the evidence and closes the operational mystery with containment rather than a speculative attribution.
- Bounded owner proof: `pwsh -NoProfile -NonInteractive -File scripts/lfm2-vl/test-bounded-oracle.ps1` passes harmless normal-exit, timeout/descendant, owner-exit, concurrent-name-refusal, suspended-start, assign-before-resume, and exact-PID-absence cases. The wrapper defaults to a 24 GiB ceiling, rejects limits above 75% of physical RAM, defaults CUDA graphs off, and writes atomic JSON evidence.
- Installed oracle: `C:\llamacpp\llama-mtmd-cli.exe`, build b9981 / `(34558825a)`, 82,944 bytes, SHA-256 `01e191f9dd389b6e3b091eeaa8b6142784bd0e1b0e19ed7c67039afc6626ae1d`
- Manual current comparison: `C:\llamacpp\tools-b10344\llama-mtmd-cli.exe`, 84,480 bytes, SHA-256 `78ef208334fec62d62068cfd242a0b7358c602211125ceead3dd82b1347f717c`; inventoried read-only and not used as the pinned authority.
- Pinned owner oracle: ignored bundle `artifacts/llama-oracle/74ce1574-cuda-sm89/bundle`, exact source `74ce15741b420b8d6f12e720398458b576c51c2c`, CUDA 13.3/SM89/MSVC 19.33, executable SHA-256 `848e638069699149210b70945bdbb422494d7d03b8a18d7fb31a240d10e8abd0`. The parallel-1 build exited 0 with peak Job Object memory `7,889,661,952` bytes. Its bounded no-model probe reports `version: 10335 (74ce15741)`, peaks at `291,172,352` Job bytes, and verifies suspended assignment, exit 0, and PID absence. `bundle-manifest.json` records the complete EXE/DLL closure and hashes; no model was loaded.
- Text GGUF: local fine-tuned SFT derivative, 219,310,432 bytes, SHA-256 `84540fa23696ab9000f4a670b72e3405962264a920c3b7582d0e5a38b978abae`; exact bounded header ends at byte 2,387,296, contains 27 metadata records and 148 tensors, and reports LFM2 hidden width 1,024, 16 layers, vocabulary 65,536, context 128,000, image token 396, and EOS 7
- MMProj GGUF: 102,815,168 bytes, SHA-256 `ebfc428baa37efad8bae93864f914b2634a09009f91ad59f974fe1a1565d8561`. Its size and complete-file hash exactly match `LiquidAI/LFM2.5-VL-450M-GGUF@166cd80bbe157dc86d65f964eb8cc6a2cede62ca`, proving the local Q8_0 MMProj is byte-for-byte official.
- Tokenizer: pinned `LiquidAI/LFM2.5-VL-450M@fc6221ca597f3315e4f82fc2df606783267b34ba/tokenizer.json`, 4,733,040 bytes, SHA-256 `f3910942aa907c48b0cc20ec426ee38bfa8dcda8feecf035ced981918cb30f14`; image token 396. The unrelated local 2.6B tokenizer was rejected because its image token 124,907 is outside this model's 65,536-token vocabulary.
- Image: `candle-examples/examples/yolo-v8/assets/bike.jpg`, 182,991 bytes, SHA-256 `317e4a9d2d2be7859ba0ab8726a526f5ece9d77daf92857f3e93fb7b367824c1`, source dimensions 800x556
- Aligned structure: llama.cpp and Candle used the same text/MMProj/tokenizer/image, deterministic greedy settings, 4,096-token context, eight requested tokens, and equivalent chat framing. Both produced 608x416 vision input, 247 projected tokens, and 268 prompt tokens; Candle recorded the image span as `[5, 252)`.
- Exact output agreement: both runtimes decoded `A group of cyclists race on a road`. Candle generated IDs `[542, 2514, 803, 62480, 7736, 884, 768, 6671]` and tokens `["A", "Ġgroup", "Ġof", "Ġcyclists", "Ġrace", "Ġon", "Ġa", "Ġroad"]`; cache reset replay was exact. Candle prefill full-logit SHA-256 was `b2f21e55e855d162ecb3a4a91fdda102728c76c5e39c489377fb6ddae66d287b`.
- Claim boundary: this proves same-artifact preprocessing structure and greedy decoded-sequence/output behavior for the local fine-tuned text GGUF plus official MMProj. It does not prove official-base text parity, installed-build identity with the pinned llama.cpp commit, or component/logit equality because `llama-mtmd-cli` exposes no stable intermediate/logit dump.

## Bootstrap Proof

- Date: 2026-08-09 22:35 EDT (`2026-08-10T02:35:09Z` to `2026-08-10T02:35:12Z`)
- Environment: WSL2 `NVIDIA-Workbench`; Ubuntu 22.04.5 LTS; Linux `6.6.87.2-microsoft-standard-WSL2`; CPU-only lane
- Verification HEAD: `31f35b147389700ed2a178ee66a91c3cc25cc80d` with bootstrap paths staged in the detached Linux verification worktree
- Command: from `/tmp`, `bash /home/workbench/code/candle-lfm2-vl-verify/scripts/lfm2-vl/verify-baseline.sh`
- Results: passed formatting; locked/offline checks for `candle-core`, `candle-nn`, `candle-transformers`, `lfm2`, and `quantized-lfm2`; staged and unstaged diff checks
- Local-only lockfile SHA-256: `4e059ffe6035520ca6553303932173eba562f4985f82931a90129eea9849ce54`
- Retained baseline log SHA-256: `a4f77d1b007eb267865be01ef1c239754ac0e093dd1c27ad457d77242b614f22`
- Retained environment log SHA-256: `5f4fd70b4dd5ca6a956c9678d386598ca2ff6bcdb2e75ef3ba3aa6a10775e4d8`

## Environment Snapshot

- WSL2 distribution: `NVIDIA-Workbench`
- Linux home: `/home/workbench`
- Rust compiler: `rustc 1.97.1 (8bab26f4f 2026-07-14)`
- Cargo: `cargo 1.97.1 (c980f4866 2026-06-30)`
- Python: `Python 3.10.12`
- CMake: `cmake 3.22.1`
- Ninja: missing; optional for current gates
- Reference Python: isolated `.venv` with a complete checked-in CPU-lane dependency lock

## Proven

- The untouched Candle 0.11 baseline and existing dense/quantized LFM2 examples compile in the locked, offline CPU lane.
- Every external implementation and model reference is pinned to an immutable revision with path, purpose, authority, license, and adaptation boundary.
- Both official checkpoint tensor namespaces and representative shapes were read from safetensors headers without reading tensor payloads.
- The 450M effective FFN width is 4,608 and the 1.6B width is 8,192; the production headers confirm both.
- Both checkpoints omit `lm_head.weight`, confirming the required tied-output loading path.
- The source-lock patch changes no Candle Rust source, Cargo manifest, lockfile policy, or runtime dependency.
- The pinned official Transformers LFM2, SigLIP2, and LFM2-VL classes execute deterministically in the tiny-random harness, including multimodal prefill and incremental cache reuse.
- Config-only mode is stdlib-only and production model loading remains guarded by explicit production, load, and download flags.
- The tiny fixture deliberately omits the tied `lm_head.weight` duplicate, preserving the production checkpoints' missing-head loading contract.
- The complete Phase 1 text gate passes in the Linux-home CPU/offline lane: all 5 focused LFM2 tests, all 18 `candle-transformers` library tests, both existing LFM2 examples, and the full locked/offline baseline are green.
- Phase 1 is checkpointed at `f660b8e3f2b4560f133356864e012be83f29d9c0` and tagged `lfm2-vl-phase-1-text`.
- The focused Phase 2 SigLIP2 gate is green: all 7 tests pass with the exact stage errors recorded above; the Phase 2 checkpoint/tag is complete at `74e109aec5f9801cfead3eeb27fe3f93ac646b84` / `lfm2-vl-phase-2-siglip2`.
- The Phase 3 focused gate is green at 11/11, the SigLIP2 repeated-crop regression is green at 8/8, and the `candle-transformers` library gate is green at 37/37. Phase 3 is checkpointed at `37264b49cf74d0cf7697317eda0183f084db6ff8` and tagged `lfm2-vl-phase-3-native-composite`.
- The Phase 4 Rust-native raw-image and prompt path is green at 24/24 against all required pinned fixtures. Packed integer metadata, exact prompt strings/IDs/spans, crop ordering, and fixture regeneration are exact; normalized pixel values differ by at most `1.192092896e-7`.
- Phase 5 is checkpointed at `1535a0a5fef09f243811b83553b9c75baad78ee2` / `lfm2-vl-phase-5-hybrid`; split/native image features are exact and deterministic quantized-text hybrid prefill/decode remains within `4.457309842e-5`.
- The Phase 6 direct GGUF dense compatibility loader has exact dense/native image features, Q8_0-dequantized feature error `8.463021368e-5`, and direct-hybrid prefill/decode equal to the Phase 5 deterministic bounds.
- Official F16 and Q8_0 MMProj physical shapes, dtype placement, metadata, and names are locked from exact zero-payload header ranges; only the patch tensor requires a layout inverse.
- The Phase 7 native-Q8 path retains eligible GGUF weights as `QMatMul::QTensor`; the two-layer all-linear fixture reaches cosine `0.999923348`, and the committed hybrid fixture stays within `1.650899649e-4` prefill drift with exact cache reset.
- Shared request-wide vision limits now reject zero, one-over, overflow, above-hard-ceiling, malformed packed metadata, and oversized derived surfaces before expensive allocation or MMProj device transfer while preserving every existing tiny fixture result.
- The `lfm2-vl` example now exposes explicit dtype and MMProj execution intent, preserves original path and device flags, rejects invalid strict-Q8 policy before file I/O, and reports requested versus resolved policy.
- The example now loads an unmodified local unified Hugging Face directory from single or indexed safetensors, validates the entire normalized tensor contract before mapping, honors tied output weights, pairs processor/tokenizer/config inputs, and resolves text/vision dtype independently by device.
- The deterministic runner covers native and hybrid image prefill, cached decode, exact reset replay, finite full-logit hashes, stable top-k/token evidence, one-line JSON, and bounded external image/prompt/model-file diagnostics.
- Native, split-MMProj, and direct-GGUF inference evidence identifies and hashes every exact consumed file; directory paths are not accepted as artifact identity.
- The local fine-tuned text GGUF and byte-for-byte official Q8_0 MMProj produce the exact same eight-token caption under aligned deterministic Candle and llama.cpp execution.
- The Windows bounded-oracle smoke suite proves suspended Job Object assignment before resume, timeout and owner-exit tree cleanup, concurrency refusal, and exact PID absence without loading a model.
- The pinned llama.cpp b10335 CUDA/SM89 bundle is source-, build-, and file-identified and passes a 512 MiB/30-second bounded no-model identity probe with no residual process.
- Tiny-fixture dense parity is within `2.38418579e-7` for hidden states and `2.98023224e-8` for logits; production-checkpoint and GGUF numerical parity remain unclaimed.

## Known Conflicts

- Official config context is 128,000 while model cards advertise 32,768; construction follows config and production policy remains unresolved.
- Numeric IDs for image wrapper, row/column, and thumbnail marker strings must be exported by the tokenizer harness; only image placeholder ID 396 is config-explicit.
- llama.cpp PR #25524 for reading LFM2 tiling parameters from GGUF metadata is open and unmerged; official processor config remains authoritative.
- The official MMProj headers omit all three tiling metadata keys; direct loading therefore depends on pinned architecture defaults or an explicit processor document.
- The local WSL verifier exposes an RTX 4090 through the driver but has no Linux CUDA toolkit or `nvcc`; the committed distinct-device test remains an owner-scoped execution gap.
- The legacy `C:\llamacpp` runtime is build `b9981` / `(34558825a)` and the manual `tools-b10344` bundle is a newer current-master comparison. Neither substitutes for the exact pinned b10335 owner build.
- The only local text GGUF is a fine-tuned game-QA SFT derivative, not the official base checkpoint. Its pairing with the pinned official tokenizer and byte-identical official MMProj is proven for same-artifact execution, but it cannot serve as official-base text parity evidence.
- `llama-mtmd-cli` exposes deterministic sampling controls but no stable logits or intermediate-tensor dump contract, so local llama.cpp can currently prove same-artifact prompt/token/output behavior, not component-tensor equality by itself.
- A completed `llama-mtmd-cli` run remained attached under Codex with approximately 131.5 GB private memory, while normal exact-PID termination was denied or timed out. PID disappearance did not restore usable host performance; restart was required. WER leak evidence, virtual-memory pressure, related upstream CUDA/MTMD reports, and a possible Codex token/job boundary are recorded, but none is proven as the unique cause; see F-0008.

## Blockers

- None for starting official 450M native CPU-F32 work or the pinned llama.cpp lane: containment and the no-model identity probe are green. Git publication still needs an accessible `origin`; this worktree currently has none, and local `gh` is unauthenticated. Official-base production payload parity, the 1.6B checkpoint, executed native-Q8 CUDA, and lower-bit evidence remain incomplete and unclaimed.

## Active Files

- `candle-transformers/src/models/lfm2.rs`
- `candle-transformers/src/models/quantized_lfm2.rs`
- `candle-transformers/src/models/siglip2.rs`
- `candle-transformers/src/models/lfm2_vl/`
- `candle-transformers/src/models/lfm2_vl/gguf.rs`
- `candle-transformers/src/models/lfm2_vl/linear.rs`
- `candle-core/src/quantized/gguf_file.rs`
- `candle-vlm/`
- `candle-vlm/src/lfm2_vl/config.rs`
- `candle-vlm/src/lfm2_vl/processor.rs`
- `candle-vlm/src/lfm2_vl/prompt.rs`
- `candle-examples/examples/lfm2-vl/`
- `candle-examples/examples/lfm2-vl/runner.rs`
- `tools/lfm2_vl/reference/inspect_gguf_header.py`
- `tools/lfm2_vl/reference/test_gguf_header.py`
- `tools/export_lfm2_vl_mmproj.py`
- `scripts/lfm2-vl/run-bounded-oracle.ps1`
- `scripts/lfm2-vl/test-bounded-oracle.ps1`
- `tests/fixtures/lfm2_vl_mmproj_tiny/`
- `candle-transformers/src/models/mod.rs`
- `candle-examples/examples/lfm2/main.rs`
- `tests/fixtures/lfm2_vl_processor_tiny/`
- `tools/lfm2_vl/reference/export_processor_fixture.py`
- `docs/lfm2-vl/DECISIONS.md`
- `docs/lfm2-vl/PARITY.md`
- `docs/lfm2-vl/MOD_MANIFEST.md`
- `docs/lfm2-vl/FAILURE_LOG.md`
- `docs/lfm2-vl/STATUS.md`

## Next Task

NR-5B — obtain the pinned official `LiquidAI/LFM2.5-VL-450M@fc6221ca597f3315e4f82fc2df606783267b34ba` native files only through the guarded production path. Record repository, revision, filename, size, and SHA-256; preflight host commit/physical/GPU memory; run CPU F32 first; and compare selected processor, vision, projector, merge, prefill, and cached-decode tensors against the pinned Transformers oracle. Use the bounded llama.cpp owner only for a later same-artifact comparison. Done when every selected production tensor is within the specified tolerance, the deterministic trace replays exactly, all consumed files are identified, the process tree is absent, and post-run host memory is healthy. Do not start 1.6B or CUDA inference before this gate is green.

## 2026-08-10 Windows-First Verification Handoff

The owner clarified that native Windows is the intended product/runtime platform and WSL is a useful OS-agnostic replay. The platform decision was recorded as D-0029; the current WSL-owned `.git` pointer remains only a checkout-specific Git constraint.

Native preflight found Cargo/Rust `1.91.0` on `stable-x86_64-pc-windows-msvc`, Visual Studio 2022 Build Tools, CMake, and Ninja. No `llama*` process was resident, and `cargo fmt --all -- --check` passed. The ignored local lockfile was 189,832 bytes with SHA-256 `7292957b78b688fe2d8d0f61ba5987b92638d6138a0faa9a13db014d09b06a26`.

The bounded command `CARGO_NET_OFFLINE=true`, `CARGO_BUILD_JOBS=2`, `cargo test --locked --offline -p candle-transformers models::lfm2::tests::flash_attention_without_feature_returns_an_error -- --exact` stopped before compilation: the Windows Cargo cache offered `thiserror` through `2.0.19`, but the lockfile requires `2.0.20`. No dependency, model, or runtime was downloaded. This is an environment-blocked Windows lane, not a failed source test; TODO P0 owns the deliberate cache hydration and offline rerun.

The same focused command was deliberately re-run at `2026-08-10T20:42:27-04:00` with `cargo 1.91.0`, `rustc 1.91.0`, `CARGO_NET_OFFLINE=true`, and `CARGO_BUILD_JOBS=2`. Cargo reproduced the identical locked-resolution error before compilation (`thiserror ^2`, locked to `2.0.20`; cached candidates through `2.0.19`). No process, model, lockfile, or dependency state changed. The next action remains an owner-authorized, bounded cache hydration; no implicit network fetch was attempted.

The continuation integrity closeout at `2026-08-10T20:43:40-04:00` passed native formatting, summary-bank validation, JSON parsing, and documentation whitespace checks. Windows Git could not inspect the linked WSL-owned worktree (`fatal: not a git repository: (NULL)`), and the direct non-elevated WSL retry returned `E_ACCESSDENIED`; the prior WSL diff/manifest result remains the last green Git-owned check. No source, model, dependency, or process state changed.

## 2026-08-10 Native Windows P0 Completion and LFM2 Safety Hardening

Owner-authorized hydration made the exact locked `x86_64-pc-windows-msvc` dependency set available without changing the ignored local lockfile or downloading a model. Native Windows used Cargo/Rust `1.91.0`, `CARGO_NET_OFFLINE=true`, `CARGO_BUILD_JOBS=2`, and the bounded target directory `target-native`.

The current-tree verification window ran from `2026-08-10T21:00:24-04:00` through `2026-08-10T21:01:04-04:00`. `cargo test --locked --offline -p candle-core -p candle-transformers -p candle-vlm --quiet` passed every library, integration, and doc-test lane; transformer unit tests were 56/56, generation 5/5, NMS 8/8, and VLM 29/29. `cargo test --locked --offline -p candle-examples --example lfm2-vl --quiet` passed 26/26. Offline `cargo check` passed for `lfm2`, `quantized-lfm2`, and `lfm2-vl`; formatting and the focused LFM2 suite also passed. No `llama*` process was resident after the run.

The source hardening closes an external-input safety gap: `Config::validate` now rejects zero or incompatible attention dimensions, invalid rotary/norm values, zero convolution cache, unrepresentable positions, and shape arithmetic overflow before model/cache construction. Cache creation uses the validated position range, sequence-position addition is checked, and model forwarding rejects ranges beyond the rotary cache. Two focused regressions cover malformed dimensions and position/index overflow. This preserves valid 450M/1.6B normalization while converting previously panic-prone or silently truncated inputs into actionable errors.

The pinned official 450M snapshot was already present in the local Hugging Face cache at revision `fc6221ca597f3315e4f82fc2df606783267b34ba`; no production download was needed. Its Windows symlinked snapshot was rejected by the native immutable-inventory loader because the symlink targets live outside the supplied model directory. A regular-file copy was made under the system temporary directory, loaded with `--cpu` and no prompt, then removed after the proof. The run passed from `2026-08-10T21:06:37-04:00` through `2026-08-10T21:06:42-04:00` with 349 tensors, 897,484,568 model bytes, 12 vision layers, 16×1024 text, image token 396, processor max patches 1024, tied output embeddings, and F32 CPU placement. Exact source file sizes and SHA-256 values are retained in `PARITY.md`; no component parity or production inference claim is made.

The LFM2 safety slice added checked configuration, cache-position, and sequence-position validation with focused malformed-input regressions; the native Windows focused LFM2 lane is now 7/7 and the affected full transformer lane is 56/56. The LFM2-VL example parser now boxes `ParseOutcome::Run(Args)`, preserving the CLI contract while satisfying the current `large-enum-variant` lint. Current-tree strict scoped Clippy passed at `2026-08-10T21:16:29-04:00` for core/transformer/VLM libraries and the LFM2-VL example under Rust 1.91.0 with `-D warnings` and the five valid allowances: `needless-borrows-for-generic-args`, `manual-filter`, `manual-is-multiple-of`, `needless-range-loop`, and `manual-contains`.

Added the guarded `tools/lfm2_vl/reference/production_trace.py` path for the remaining NR-5B evidence. It requires explicit production and model-load opt-in, an external regular-file image and output directory, a non-empty prompt, CPU F32, deterministic single-thread execution, bounded input/patch/decode sizes, and a bit-exact prefill cache-reset check. It records processor inputs, vision hooks, projector input/output, merged embeddings, prefill logits, greedy cached-decode logits, and file/package identity without serializing weights. Compile-only and fail-closed CLI checks passed; no production trace ran because the pinned Torch/Transformers environment is still unavailable on native Windows.

## 2026-08-10 Gknome Adoption Gate

The Gknome worker exhausted its usage allowance before final handoff. Its current source was copied into a fresh secret-free disposable directory, initialized as a clean local `main` repository, and verified independently. `pwsh -NoProfile -File tests/Test-Adoption.ps1 -AsJson` passed 45 assertions in 52.3 seconds. The suite covered WSL `.git` recognition/refusal, compatible bank preservation, generated context/project tests, unsafe/incompatible bank conflicts, zero-mutation rollback backup preflight, tampered-plan refusal, transaction rollback, reparse refusal, secret pruning, and zero secret-value exposure.

The subsequent Candle dry run returned `status=blocked` and applied zero files. It identified exactly four root-authority conflicts (`.gitignore`, `AGENTS.md`, `README.md`, and `summary_bank.json`) while leaving the bank byte-identical at SHA-256 `67594972afc2bfdde4279b7708aa0a25bba94f7a258ff21d9b6cc20fe27f1e9e`. Review also found 3,384 ignored `artifacts/` paths and five `.pytest_cache/` paths in the hashed adoption inventory. No apply or repair followed; F-0010 and TODO C1 own the unresolved integration.

After recording the new Gknome issue route, the current bank hash became `2eeba50fcdbb2865120468b892c277422450aad814265e4c50dcbae4c52f2321` and its verifier remained green. Native formatting, Markdown relative links, JSON/PowerShell/Bash syntax, trailing whitespace, absence of `.gknome` residue, and absence of `llama*` processes also passed. A final WSL replay could not launch because the approval reviewer exhausted its own usage allowance; the prior WSL gate remains the last green result on the unchanged Rust/source tree, and no bypass was attempted.

## 2026-08-11 NR-5B Official 450M Native Windows CPU-F32 Parity

NR-5B completed against `LiquidAI/LFM2.5-VL-450M@fc6221ca597f3315e4f82fc2df606783267b34ba` on native Windows CPU F32. No network access, production-weight serialization, CUDA execution, commit, push, PR, or secret inspection occurred.

- Reference environment: official Python 3.10.11 x64 in the ignored `.venv`; 42-distribution Windows lock SHA-256 `d4e045f5577a67ffae3132082c933c6ea6f5a7bb27b2204bb40307acfc784286`; exact runtime/test/VCS verifier green; complete reference suite 43/43.
- Artifact identity: an external eight-file regular-file snapshot totaling 902,236,184 bytes. Its hash-only manifest is 1,981 bytes with SHA-256 `659c8421530586b6cc28c094cfcdc69719ea8626f2abc0efd9eec4ac2a68a984`. Both model lanes reverified their inputs after execution.
- P1-C dry load: the pinned Transformers class and processor loaded locally with no download and no tensor output. Wrapper exit was 0, PID cleanup was exact, peak Job memory was 2,875,105,280 bytes, and the load manifest SHA-256 was `fbb5ef8f8088089b102093d9deae37c7641e874fc9fa339d50489e067ee36351`.
- Deterministic input: a 572-byte 256x256 RGB PNG with SHA-256 `f902f8d2e47e53eafac86831cfc692001dc15870eb81d57abc3128f048d2efca`; user text `Describe this image.`; official rendered prompt retained separately and replayed verbatim; three greedy decode steps.
- Python oracle: 36-tensor bundle manifest SHA-256 `41f97daf914bd2c3eea81065ca87f1b002e869dd0dcedf010bba229646529d06`; wrapper evidence SHA-256 `08871cfb03442daebd0995ed427778ae5a609ccbc1007cf6af0c3aacc14236c6`; exit 0; PID absent; peak Job memory 4,966,543,360 bytes.
- Native replay: release executable 10,230,272 bytes, SHA-256 `338ebcbf02dbac13fabf6ce9115bdb3a91fc3316a84a9c23e1ad304fbd900d9a`; 8 GiB Job ceiling; exit 0; PID 33624 absent; peak working set 2,320,310,272 bytes; peak Job memory 2,120,413,184 bytes. Native manifest SHA-256 `286bc3c453188de38ac12a9553e60515a17aad61a57d03086c350b0f2d013345`.
- Comparison: `comparison-256-v4.json` is 11,241 bytes with SHA-256 `caaae9ad159ec8370007169bd7c486ccff96f8b547ea6a113685f0c8703bbbac`; `passed=true`, 36 tensors compared, zero failures, exact integer/input tensors, matching 12-layer stage inventory, exact cache reset, and exact artifact identity for every native-consumed config/processor/tokenizer/weight file. The largest maximum absolute delta was `0.0189208984375` at vision encoder layer 11; that tensor passed its recorded CPU-F32 allclose contract.
- Resource recovery: the final census found zero llama/model/Cargo/rustc processes, 46,049,075,200 available physical bytes, 49,654,607,872 bytes of commit headroom, and 23,420 MiB GPU memory free. The post-run report SHA-256 is `3133dc6060c2512448402bbd6bc9443de3b408a786cee890e5f15f84a71fc9c1`.

The production pass exposed and fixed three evidence-path defects before closure: process counters above `Int32::MAX` crashed wrapper sampling; native trace inventories used implementation dtype abbreviations and omitted consumed-file evidence; and the comparison CLI returned 0 even when its report contained a failed tensor. The projector range was also corrected from post-projector token ranges to the oracle's pre-projector valid-patch range.

The final current-tree Windows gate passed locked/offline formatting, checks for the four affected libraries and three examples, the complete affected core/transformer/VLM test lanes, 28/28 LFM2-VL example tests, strict scoped Clippy, Python compileall and environment-lock verification, and cross-version wrapper/preflight smoke. The pinned reference suite was 43/43 at NR-5B closure and is 47/47 after the subsequent P2 GGUF-inspection regressions. The reorganized summary bank passed PowerShell 7 and 5.1 at SHA-256 `03e6abd351579360b0ba11fe980f6f74532a3b8d9217e6bf9c7cb6d9a9b3c119`, and all 20 mod-owned Markdown files passed relative-link validation. Generated Python caches were removed after verification.

This gate proves the selected official 450M CPU-F32 component and deterministic decode contract. It does not prove the 1.6B checkpoint, official-base GGUF same-artifact behavior, CUDA, lower-bit MMProj execution, or WSL replay.

## 2026-08-11 P2 Official 450M GGUF Artifact Identity

Completed the no-inference artifact subgate for the official same-artifact GGUF comparison. The official Hugging Face file page ties `LFM2.5-VL-450M-Q4_0.gguf` to `LiquidAI/LFM2.5-VL-450M-GGUF@166cd80bbe157dc86d65f964eb8cc6a2cede62ca`. Its pre-existing local regular blob is 219,311,264 bytes with SHA-256 `6d2757dd0f0b98aea7dc90477bb5b3a0df1089be85ef92943f8cecb05121ccbf`.

The new bounded full-file inspector mode read and hashed only the exact 2,388,128-byte header prefix through the tensor-data offset. Header SHA-256 is `bdb33b992b136a77b4d807b84319a7daa43ebac15144e6336c0d9b9ef1e8ed2e`; it contains 39 metadata records, 148 tensors, dtype counts F32 55/Q4_0 92/Q6_K 1, and a declared extent exactly equal to the physical file. Selected metadata matches the official 450M text contract: LFM2, 16 layers, width 1024, FFN 4608, 128,000 context, 65,536-token GPT-2 tokenizer, BOS 1, EOS 7, and pad 0. The full UTF-8 report is retained under ignored `artifacts/official-base-gguf/` and is not a publication path.

The official Q8_0 MMProj blob and the existing `C:\llamacpp` copy are byte-identical at 102,815,168 bytes and SHA-256 `ebfc428baa37efad8bae93864f914b2634a09009f91ad59f974fe1a1565d8561`. The previously used game-QA SFT text derivative is separately 219,310,432 bytes with SHA-256 `84540fa23696ab9000f4a670b72e3405962264a920c3b7582d0e5a38b978abae` and a different 27-record/header identity, so it cannot be confused with the P2 artifact.

Inspection exposed a Windows console defect before execution: unescaped tokenizer Unicode made the full JSON print fail under CP1252. Stdout is now ASCII-escaped, retained reports remain UTF-8, and `--output ... --quiet` prevents multi-megabyte tokenizer inventories from duplicating into wrapper logs. Eight focused GGUF-inspector tests cover prefix mode, bounded full-file mode, exact lock facts, Unicode stdout, quiet output, and malformed inputs. No GGUF tensor was decoded, no model was loaded, and no inference process started.

## 2026-08-11 P2 Official 450M GGUF Same-Artifact Runtime Comparison

Completed the official-base replay sequentially under the native Windows bounded owner. Both runtimes consumed the exact official Q4_0 text GGUF (`6d2757dd0f0b98aea7dc90477bb5b3a0df1089be85ef92943f8cecb05121ccbf`), official Q8_0 MMProj (`ebfc428baa37efad8bae93864f914b2634a09009f91ad59f974fe1a1565d8561`), and 256x256 deterministic image (`f902f8d2e47e53eafac86831cfc692001dc15870eb81d57abc3128f048d2efca`). No model or build process overlapped either run.

- Candle: the already-built release executable (`338ebcbf02dbac13fabf6ce9115bdb3a91fc3316a84a9c23e1ad304fbd900d9a`) ran CPU F32 hybrid GGUF/MMProj, exited 0 in 3,449 ms, and left PID 23832 absent. Its 8 GiB Job peaked at 918,130,688 bytes. The runner retained exact artifact evidence, 256x256 preprocessing, one whole crop, 64 projected image tokens, image span `[5,69)`, 80 input IDs, generated IDs `[1098, 4646, 5251]`, prefill-logit SHA-256 `aa2e0aa2132cb67fc33cb57523e73dee1c0cabac9362d7adbb22ea1a871d5280`, decoded `The image features`, and exact cache reset.
- llama.cpp: pinned `llama-mtmd-cli` build 10335 at `74ce15741b420b8d6f12e720398458b576c51c2c` (`848e638069699149210b70945bdbb422494d7d03b8a18d7fb31a240d10e8abd0`) ran CPU text and MMProj, exited 0 in 1,318 ms, and left PID 6124 absent. Its 8 GiB Job peaked at 1,777,582,080 bytes. It decoded exactly `The image features` and logged one MTMD chunk. The experimental CLI exposes no stable generated IDs, preprocessing dimensions, projected-token count, logits, component tensors, or cache-reset replay, so those fields remain explicitly unavailable.
- Prompt equivalence: Candle consumed the 92-byte official rendered prompt. llama.cpp received the same raw `Describe this image.` user content and applied the GGUF-embedded official template. The embedded template is the standalone pinned template plus one trailing LF; their trimmed contents are exact.
- Context boundary: Candle reports the artifact capacity of 128,000; llama.cpp was deliberately capped at 4,096 to contain KV memory. The actual sequence occupies only 83 positions (80 input plus three generated), below both limits. This is a bounded operational difference, not a claim of identical configured capacity.
- Comparison evidence: external `official-gguf-comparison-256-v1.json`, 7,026 bytes, SHA-256 `2c54cd790aef5ddcf8b053923a7ebb18ef055e9b06b6b580abd2a1eb9b92f6fd`; `passed=true`, verdict `pass_with_bounded_differences`. It records exact matches, the prompt/context explanations, every unavailable field, evidence hashes, and both cleanup records.
- Recovery: the final postflight found no llama/model process, 46,353,580,032 available physical bytes, 50,132,758,528 bytes commit headroom, and 23,422 MiB GPU free.

The first attempt to nest the wrapper behind another `pwsh -File` invocation expanded the runner argument array before the wrapper could bind it. It failed before child creation and produced no model residency. The successful runs invoke the wrapper directly in the current PowerShell process with the tested named-parameter array binding; F-0031 records this operator pitfall.

## 2026-08-11 P3 Official 1.6B No-Model Admission Forecast

Completed P3's resource-planning slice without downloading or loading the absent checkpoint. The pinned target remains `LiquidAI/LFM2.5-VL-1.6B@919fde3d022e3f90a4716006f993938ee8c2eb97`. Official HEAD responses at that revision identify one 3,193,334,216-byte `model.safetensors` object with expected LFS SHA-256 `7fc7458e4382fc6e558cfdda45857fbf9ab5b40a8bf199c9cd073003b14ac26d`; local acquisition must rehash the complete file before that identity is accepted. The seven small pinned files bring the expected eight-file regular snapshot to 3,198,084,631 bytes. The local 1.6B Hugging Face cache was absent, so no implicit network fetch followed.

The already-locked payload-free header provides 82,400 header bytes, 589 tensor records, and canonical tensor-inventory SHA-256 `24728d0ed10229e788c5b9baf25e0cc6c92c93b9cdb12ebb252a3c140a861703`. Applying the official 2,048 text width, 1,152 vision width, 27 vision layers, and 4,608 projector input to the exact selected 450M trace inventory projects 51 tensors, 182,523,192 tensor-data bytes, and an approximately 182,530,856-byte safetensors trace. This is a deterministic shape forecast, not a generated target trace.

The exact 1.6B-to-450M safetensors ratio is 3.558093732. Scaling measured 450M Job peaks and then applying a separate 1.35 safety factor yields the following center/bound pairs: Python dry load 10,229,894,076 / 13,810,357,003 bytes; Python trace 17,671,426,800 / 23,856,426,180; native trace 7,544,628,860 / 10,185,248,961. The accepted first-attempt ceilings are stage-specific: 16 GiB, 24 GiB, and 12 GiB. They must run sequentially and cannot rise automatically after a limit termination. The Python trace requires at least 32 GiB of both available physical memory and commit headroom, plus zero llama/model/Cargo/rustc processes.

Disk planning allows for both a download cache and regular snapshot, two projected traces, and 1 GiB miscellaneous evidence margin: 7,834,972,798 bytes. Acquisition therefore requires at least 12 GiB free. The planning census retained 45,540,925,440 available physical bytes, 49,234,640,896 bytes commit headroom, 243,863,638,016 bytes disk free, 23,422 MiB GPU free, and zero model/build processes. External `p3-1.6b-resource-forecast-v1.json` is 5,587 bytes with SHA-256 `0c8f3cd31cea807591356d90aa442a2a02421e86a58215c01b4bcecc12659a59`; its verdict is `ready_for_guarded_acquisition_not_inference`.

## 2026-08-11 Repository Integrity and Evidence-Publication Closure

The current-tree review reconciled stale operator documentation without moving
the P3 product gate. `START_HERE.md` now points Gknome work to TODO C2,
`PARITY.md` records the completed P2 runtime result and 29-test example gate,
and the tokenizer config-only path can retain the remaining official image
wrapper/thumbnail/row-column IDs after the 1.6B snapshot is acquired. Marker
inspection rejects missing grid markers, conflicting or aliased marker IDs,
and IDs outside the model vocabulary; runtime IDs remain config-driven.

F-0036's acquisition lesson was applied to every reviewed durable writer.
Shared Python JSON/report publication, split-MMProj export, native trace
directories, and both PowerShell evidence writers now refuse existing or
racing destinations by default. Intentional replacement remains explicit.
This removed repeated temporary-file logic while preserving the existing CLI
and evidence schemas. No dependency, model payload, network action, secret
access, commit, push, or PR was added.

`summary_bank.json` was split at measured seams: native model math versus
checkpoint loading, reference fixture generation versus environment locking,
and GGUF artifact inspection versus production parity. A focused recurring
issue route now owns exclusive publication. PowerShell 7 and 5.1 validate all
routes below 256 KiB with no path fanning out to more than four groups.

The final bounded proof is 81/81 pinned Python reference tests, 29/29 native
LFM2-VL example tests, offline checks for the four affected libraries and three
examples, Python compileall/environment-lock validation, and PowerShell 7/5.1
bounded-owner and preflight smokes. The installed `NVIDIA-Workbench` WSL lane
has no `cargo`; an offline Windows-hosted Linux-target check also stopped at
`openssl-sys` because no Linux OpenSSL sysroot is configured. The new
Linux-specific native-trace collision regression is therefore truthfully
deferred to TODO C3; no network or toolchain install was substituted.

## 2026-08-11 — P3.4/P3.5 official 1.6B native CPU-F32 parity

- Reused the immutable eight-file snapshot, deterministic 256x256 gradient
  image (`f902f8d2e47e53eafac86831cfc692001dc15870eb81d57abc3128f048d2efca`),
  official rendered prompt, CPU F32, single crop, and three decode steps. The
  corrected release executable was 10,791,424 bytes with SHA-256
  `1f21125cdfe107a42a608920703755c499c7c75cae637b834724d78b175887e0`.
- The bounded native owner record
  `C:\DevStuff\candle-oracle\evidence\p3-1.6b-native-trace-f32-corrected-owner-20260811T214952Z.json`
  records PID 4788, exit 0, 29,486 ms, peak Job memory 6,845,521,920 bytes
  under the 12 GiB ceiling, and exact cleanup. The 786-byte combined log has
  SHA-256 `8da2c7137c0f5234bd5e46ca9621dbf5b0f6db75e220eb7cad2b69dc224991ac`.
- The external native bundle contains 51 tensors and 182,528,392 safetensors
  bytes, exact inputs, 80 input tokens, 64 projected image tokens, exact cache
  reset, and generated IDs `[1098, 4646, 40027]` (`The image depicts`).
- The phase-contract comparison report
  `C:\DevStuff\candle-oracle\evidence\comparison-1.6b-contract-v3-20260811T220300Z.json`
  has SHA-256 `9a0b16256a222678f9dce1282660e49fc6d19103cc6dd6a53c824bb58a6412c0`,
  `passed=true`, 51/51 tensors, and zero failures. CPU F32 acceptance keeps
  exact integer/input checks, uses a `<=2e-5` resized-position bound, a
  `<=1e-3` prefill-logit bound, and allclose-or-cosine (`>=0.99999`) for
  vision/projector/hidden-state stages. This records cross-kernel reduction
  drift explicitly; it is not an unbounded tolerance relaxation.
- The localized source fix routes SigLIP2 encoder pre-norms through Candle's
  stable two-pass F32 LayerNorm implementation, with a large-offset regression
  test. The F64 experiment was rejected because it increased the valid trace's
  failures and is not part of the retained source.
- The final clean postflight
  `C:\DevStuff\candle-oracle\evidence\p3-close-final-postflight-clean-20260811T221143Z.json`
  has SHA-256 `1f4399ed6bfbbbf6c6b400054c0cbfebac6fcc8c28ef4d204fdcefbb6fdc4030`,
  zero tracked model/build processes, 44,067,688,448 available physical
  bytes, 49,131,601,920 bytes commit headroom, and 23,463 MiB GPU free.
- Local focused verification passed: `cargo fmt --all -- --check`,
  `cargo test --locked --offline -j 2 -p candle-transformers siglip2 --
  --nocapture` (9/9), affected `cargo check` for `candle-transformers` and
  the `lfm2-vl` example, and pinned `pytest tools/lfm2_vl/reference -q`
  (82/82). P3 is closed; P4.1 is the next active task.

## 2026-08-11 — P4.1 public CPU-text device policy

- Added `--text-cpu` to the native and hybrid LFM2-VL example command forms.
  The existing `main.rs` policy consumer now resolves CPU text with the normal
  selected vision device, while `--cpu` remains authoritative for both
  components.
- The documented matrix is accelerator/accelerator by default,
  accelerator/CPU with `--vision-cpu`, CPU/accelerator with `--text-cpu`, and
  CPU/CPU with `--cpu`. Existing flags and report schemas remain unchanged.
- Added focused parser/policy coverage for all four placements, `--cpu`
  precedence, help exposure, and the controlled trace-lane rejection when
  `--text-cpu` is used without `--cpu`.
- The example README now documents the CPU-text/accelerator-vision command and
  placement matrix. The focused argument suite passed 12/12 and the locked,
  offline LFM2-VL example check passed. No model or CUDA runtime was started.
- P4.1 is complete when the public route is selectable, prior flags retain
  behavior, tests and help agree, and the affected example compiles; those
  conditions are now met. P4.2 is the next active gate.

## 2026-08-11 — P4.2 bounded native CUDA/distinct-device proof

- Native Windows CUDA identity was recorded as `nvcc` 13.3.33, Cargo/rustc
  1.91.0, RTX 4090 driver `32.0.16.1088`, and an MSVC target. The first bounded
  compile exposed a CUDA 13.3 CCCL requirement for MSVC's conforming
  preprocessor; `candle-kernels/build.rs` now passes
  `-Xcompiler /Zc:preprocessor` to both PTX and static-library builds.
- The corrected bounded native-loader owner passed the existing CUDA-gated
  distinct-device test 1/1. Owner evidence is
  `C:\DevStuff\candle-oracle\evidence\p4-2-native-cuda-distinct-owner-20260811T183000Z.json`
  (SHA-256 `57bd3b15081c61c3b1e64ff24d0dabbb2c344dac033446751daad0849d237de7`),
  with log SHA-256
  `bcc59ec9dca523955aefdcfdd1d1668317e2a2dd6b0d5e3b9db2006d35de6cd4`,
  2,691,182,592-byte peak Job memory under 16 GiB, and exact PID cleanup.
- The companion transformer test
  `split_vision_cuda_text_cpu_transfers_only_projected_features` passed 1/1,
  proving CUDA vision, CPU text, projected-feature-only transfer, and hybrid
  prefill agreement (`max_abs=4.456564784e-5`). Its owner SHA-256 is
  `ca73e16f06d30396497e2500061229e59ea1b93e5c849339d73fed04839f7227` and
  log SHA-256 is
  `1b1806537b1bbb4838cdbad16b7f88f02122537951bc065aed64d6c1e88dd3e6`.
- Final postflight
  `C:\DevStuff\candle-oracle\evidence\p4-2-postflight-clean-20260811T183800Z.json`
  (SHA-256 `76b33d493f2b82cd00b253acc74bd31a21478cf0a70daef746e767707abcf7aa`)
  recorded zero tracked/llama processes, 43,408,338,944 available physical
  bytes, 47,523,815,424 bytes commit headroom, and 23,421 MiB GPU free.
- P4.2 is complete when the toolkit builds, both distinct-device tests pass,
  only projected features cross devices, the bounded owner exits cleanly, and
  host/GPU resources recover; those conditions are met. P4.3 is the next gate.

## 2026-08-11 — P4.3 official 450M CUDA parity

- What: Proved the admitted official 450M native checkpoint on all-CUDA F32,
  CPU-text/CUDA-vision F32, and all-CUDA BF16 placements under sequential
  bounded Windows owners.
- Why: Close the production CUDA parity gate after the tiny distinct-device
  proof, while preserving a truthful CPU-BF16 boundary and exact cleanup.
- When: 2026-08-11, after the P4.2 green gate and final executable rebuild.
- Where: `candle-kernels/src/cast.cu`,
  `candle-core/tests/custom_op_tests.rs`,
  `candle-transformers/src/models/lfm2_vl/linear.rs`, and
  `candle-examples/examples/lfm2-vl/{main.rs,args.rs}`.
- How: Registered the missing CUDA `cast_i32_f32` kernel, materialized dense
  linear inputs before CUDA matmul, made `--text-cpu` create CUDA vision
  independently, and rejected explicit BF16 on CPU components before model
  loading. The final executable SHA-256 is
  `5b147767e5c45074035d884eaa0b1111ee0ebc6dbf5ed098ee8f120539a8a669`.
- Evidence: all-CUDA F32 exited 0 with peak Job memory 3,474,706,432 bytes;
  CPU-text/CUDA-vision F32 exited 0 at 3,241,332,736 bytes; all-CUDA BF16
  exited 0 at 2,783,182,848 bytes. Both F32 routes generated
  `[1098, 4646, 5251]`, projected 64 image tokens, matched all baseline top-k
  IDs, and reset cache exactly. Guarded CPU-BF16 rejection exited 1 before
  model load with peak Job memory 772,743,168 bytes. Every owner PID was
  absent after cleanup.
- Done when: Official 450M all-CUDA F32/BF16 and CPU-text/CUDA-vision F32
  execute with parity evidence, the unsupported CPU-BF16 case fails early,
  and no model/build process remains. These conditions are met; P4.4 is next.
- Verification: bounded owner records/log hashes are recorded in `STATUS.md`
  and `PARITY.md`; targeted CUDA cast/linear regressions passed 1/1 each;
  argument tests passed 13/13; final CUDA release build passed; no secrets or
  model weights were added to the repository.

## 2026-08-11 — P4.4 diagnostic timing baseline

- What: Added an opt-in `--timings` diagnostic and captured a bounded,
  sequential all-CUDA F32 timing baseline for the official 450M checkpoint.
- Why: P4.4 requires measured optimization; generation must be isolated from
  model load, preprocessing, vision, and the intentional cache-reset replay
  before changing a hot path.
- When: 2026-08-11, after the green P4.3 CUDA parity gate.
- Where: `candle-examples/examples/lfm2-vl/{args.rs,main.rs,runner.rs,README.md}`
  and the P4.4 status/parity records.
- How: Report stage durations only to stderr, preserve the versioned JSON
  evidence, rebuild under a 16 GiB Job ceiling, and run the exact 450M fixture
  three times sequentially. Model load was 435.885–452.501 ms, vision
  38.037–39.186 ms, first generation 446.959–469.142 ms, cache-reset replay
  419.065–444.422 ms, and total inference 1,388.056–1,462.027 ms.
- Done when: The diagnostic is documented, help-visible, parser/full-example
  tests pass, the bounded artifact and owner evidence are recorded, and JSON
  output remains schema-stable. These conditions are met; the optimization
  itself is not claimed until the decode/cache microbenchmark is repeatable.
- Verification: `cargo fmt --all -- --check`; full LFM2-VL example tests
  32/32; bounded offline CUDA release rebuild exit 0; `--help` smoke; three
  sequential all-CUDA F32 owners exit 0 with exact PID cleanup; no model
  weights, caches, or secrets entered the repository.

## 2026-08-11 — P4.4 benchmark audit and rejected candidate

- What: Audited a one-line-per-token ShortConv weight-view cache candidate
  against the exact official prompt and reverted it when the comparison was
  not cleanly attributable.
- Why: A performance change is not complete until the measured improvement is
  reproducible under the same prompt, artifact, host, and resource contract.
- When: 2026-08-11, during the first P4.4 decode/cache probe.
- Where: Candidate seam was `candle-transformers/src/models/lfm2.rs`; the
  retained code is unchanged. The pitfall is recorded as F-0047.
- How: The initial long-token series accidentally used a literal PowerShell
  backtick-newline prompt. The corrected official prompt preserved generated
  IDs and the prefill-logit hash, but concurrent EdgeSymbio Cargo/rustc work
  contaminated the timing window and the post-change sample was slower.
- Done when: The candidate is either proven by a quiet exact-prompt series or
  removed, and the active TODO states the remaining proof. Removal and the
  explicit rejection are complete; P4.4 itself remains active.
- Verification: `cargo fmt --all -- --check`; source diff confirms no retained
  `lfm2.rs` change; corrected owners exited 0 with exact PID cleanup; F-0041
  and F-0047 record the prompt/host controls.

## 2026-08-11 — C3 WSL trace-publication replay

- What: Replayed the Linux-specific native trace destination-race regression in
  the explicit `NVIDIA-Workbench` WSL2 distribution.
- Why: Close the secondary no-clobber portability task without installing a
  toolchain or treating hosted CI as evidence.
- When: 2026-08-11, after the WSL distribution exposed an existing Rust
  toolchain and the native Windows 32-test example lane was green.
- Where: `candle-examples/examples/lfm2-vl/trace.rs`, using the existing
  `trace::tests::trace_publication_does_not_replace_a_racing_directory` test.
- How: Ran `cargo test --locked --offline -j 2 -p candle-examples --example
  lfm2-vl trace::tests::trace_publication_does_not_replace_a_racing_directory`
  with `CARGO_TARGET_DIR=/home/workbench/code/candle-lfm2-vl/target`. Cargo and
  rustc were 1.97.1 on Linux 6.6.87.2-WSL2; the test passed 1/1 and no
  temporary `candle-*` directory remained.
- Done when: The exact Linux test compiles and passes without replacing the
  competing directory, temporary output is absent, and the native Windows
  example gate remains green. These conditions are met; C3 is complete.
- Verification: WSL exact test exit 0; temporary-path inventory; native
  Windows `cargo test --locked --offline -j 2 -p candle-examples --example
  lfm2-vl` 32/32; WSL manifest verification; `git diff --check`.

## 2026-08-11 — C1 modular source layout

- What: Split the largest LFM2-VL production files into bounded same-module
  source units while keeping wrappers, private name resolution, public APIs,
  evidence schemas, and tests stable.
- Why: Reduce context and merge pressure without introducing a generic VLM
  abstraction or changing runtime behavior.
- When: 2026-08-11, after the existing P3/P4 parity gates and during the
  owner-reviewed main integration.
- Where: LFM2 text/cache, SigLIP2, GGUF, weights, native composite, processor,
  prompt, runner, and native-loading wrappers plus their `include!` parts.
- How: Moved only proven responsibility seams into the new source units,
  retained tests in wrappers, added `MODULE_LAYOUT.md` and
  `verify-module-layout.py`, routed the new files through `summary_bank.json`,
  and preserved our stable LayerNorm and timing diagnostics at their new
  seams.
- Done when: Every wrapper/part stays within the documented size limits,
  include inventories match, compilation and focused/full tests remain green,
  and the mod manifest accounts for every new path. These conditions are met;
  C1 is complete.
- Verification: module-layout verifier passed; Windows locked/offline library
  and example checks passed; the LFM2-VL example suite passed 32/32; the
  focused SigLIP2 stable-LayerNorm test passed 1/1; summary-bank and
  mod-manifest verifiers passed.

## 2026-08-11 — S4 release-integrity closeout slice

- What: Closed the self-mutating one-shot backlog workflow from the publication
  tree, synchronized the opt-in timing diagnostic around CUDA device work, and
  moved the remaining performance experiment to a future PERF-1 backlog item.
- Why: A write-enabled workflow that edits and pushes project state is not a
  safe release control, and unsynchronized stage timings can include queued
  work without making that boundary visible.
- Where: `.github/workflows/lfm2-vl-backlog-harness.yml`,
  `candle-examples/examples/lfm2-vl/runner/{run,runtime}.rs`, `main.rs`,
  `docs/lfm2-vl/{TODO,STATUS,PARITY,START_HERE}.md`, and the release docs.
- How: Deleted the workflow rather than repairing or disabling it; added
  resolved-device synchronization before and after timed model stages and
  labeled the output `sync=cuda-device-complete`; kept no speculative source
  optimization after the noisy P4.4 measurements.
- Done when: No current source references the workflow, timing output states
  its synchronization boundary, JSON evidence is unchanged, and P4.4 has no
  unproven optimization claim. These conditions are met locally.
- Verification: `cargo fmt --all -- --check`; locked/offline package and
  example checks; the LFM2-VL example suite 34/34; PowerShell summary-bank;
  WSL mod-manifest; WSL `git diff --check`; and strict example Clippy all pass.
  The temporary branch head tree is byte-identical to squashed main commit
  `6ea6aef5`; it was not deleted because the guarded helper is intentionally
  main-only and remote deletion needs its own explicit authorization path.

## 2026-08-11 — Resolved device/dtype guard

- What: Changed the LFM2-VL CLI guard to validate the actual resolved vision
  and text `Device` values and reject both BF16 and F16 on CPU, with tests for
  BF16, F16, and accelerator-helper CPU fallback.
- Why: Policy flags describe intent, but a requested accelerator can resolve to
  CPU. A policy-only guard could therefore let an unsupported low-precision
  dtype reach a CPU matmul path.
- Where: `candle-examples/examples/lfm2-vl/args.rs` and `main.rs`.
- How: Pass the resolved devices into one validation function, use
  `Device::is_cpu()`, and return an actionable component/dtype error before any
  model load.
- Done when: CPU F32 remains accepted, CPU BF16/F16 fail before loading, and
  fallback is covered by a deterministic unit test. The source/tests are
  complete; official CUDA F16 and CUDA-text/CPU-vision F32 parity remain P4.5.
- Verification: Focused argument tests 16/16 and the full LFM2-VL example
  suite 34/34 pass; no production model run was started.

## 2026-08-12 — P4.5 complete resolved device/dtype matrix

- What: Closed every advertised native 450M placement/dtype route: CPU/CPU
  F32, all-CUDA F32/BF16/F16, CPU-text/CUDA-vision F32, and
  CUDA-text/CPU-vision F32. CPU components remain explicitly F32-only.
- Why: CUDA F16 and CUDA-text/CPU-vision F32 were the last unproven public
  routes; policy flags alone could not establish resolved-device behavior.
- When: After artifact rehash and an exclusive, clean host census with no
  model, Python, Cargo, rustc, or llama process.
- Where: The native `lfm2-vl` release example, resolved-device guards,
  bounded owner records under `C:\DevStuff\candle-oracle\evidence`, and the
  support-matrix documentation.
- How: Rebuilt the CUDA release offline under a 16 GiB Job limit, then ran all
  six routes sequentially under 12 GiB limits over the pinned 450M artifact,
  exact rendered prompt, and deterministic image. Every route produced IDs
  `[1098, 4646, 5251]`, the same prefill top-5 ID order, 64 image tokens, exact
  cache replay, exit 0, and PID absence. Peak Job memory ranged from
  2,412,109,824 to 3,474,620,416 bytes.
- Done when: Every advertised route has parity evidence or an explicit early
  rejection, CPU BF16/F16 fallback is guarded, and resource cleanup is exact.
  These conditions are met; P4.5 is complete.
- Verification: Artifact manifest SHA-256
  `659c8421530586b6cc28c094cfcdc69719ea8626f2abc0efd9eec4ac2a68a984`;
  release executable 65,076,736 bytes / SHA-256
  `7a9261f6808b09ffab0963f5c015661c515534c6b949ac4893f4fa8cbe0023a2`;
  six audited owner/log pairs; exact model/image/prompt/token-span checks; and
  owner-exit cleanup for every run.

## 2026-08-12 — PERF-1 isolated generation baseline

- What: Added and executed a dedicated `--benchmark-generation` lane for the
  native runner without changing `candle-lfm2-vl-inference-v1`.
- Why: End-to-end stage diagnostics included load/evidence noise and could not
  justify retaining the earlier speculative ShortConv change.
- When: After P4.5 on an empty model/build/Python census.
- Where: `runner/benchmark.rs`, CLI/runner guards and tests, the example
  README, and external bounded evidence
  `perf-1-cuda-f32-baseline-20260812T020500Z*`.
- How: Ran 10 warm-ups and 30 measured all-CUDA F32 direct
  prefill/greedy/cached-decode iterations, synchronized devices, excluded
  cache reset and evidence/tokenizer work from the timed region, and required
  exact IDs plus no more than 5% relative MAD.
- Done when: A reproducible baseline plus unchanged parity/resource evidence
  either proves a candidate's at least 10% gain or rejects it. Median was
  458.0633 ms, MAD 9.82745 ms, relative MAD 2.1454%, IDs remained
  `[1098, 4646, 5251]`, and no candidate met the retention threshold; the
  baseline is retained and PERF-1 is complete.
- Verification: Benchmark log SHA-256
  `2660209b7adc9b26eb204d50a165d78f85145b84532f8922b6fbdadc72a6e541`;
  owner SHA-256
  `a6f15d637ed340de9c7aa2188ae9e64c2e13964708244e7c0afcb7a017dd9066`;
  exit 0, 3,475,435,520 peak Job bytes, PID absent, and inference cache replay
  exact.

## 2026-08-12 — Cross-platform integrity-verifier closeout

- What: Fixed native Windows module-layout verification and reduced one
  context route below its existing 256 KiB ceiling.
- Why: `Path` stringification emitted backslashes on Windows while the
  canonical include inventory uses repository-style slashes; the
  exclusive-publication route also loaded the entire pitfall ledger and grew
  to 258 KiB.
- When: During the final post-PERF integrity audit, before publication.
- Where: `scripts/lfm2-vl/verify-module-layout.py` and `summary_bank.json`.
- How: Normalize discovered repository-relative paths with `as_posix()` and
  route the exclusive-publication group to the smaller accepted D-0042
  decision contract instead of the complete failure ledger.
- Done when: Native Windows module-layout verification passes, both PowerShell
  summary-bank lanes pass, and all routes remain below 256 KiB. These
  conditions are met; the affected route is 215.5 KiB.
- Verification: Native bundled Python module-layout verifier passed all nine
  split wrappers; PowerShell 7 and Windows PowerShell 5.1 summary-bank
  verifiers passed with the 139.0 KiB default orientation pack.

## 2026-08-12 — MVP release discoverability and support contract

- What: Completed the public LFM2.5-VL entry, crate-level orientation, exact
  device/dtype matrix, proof-level boundary, and zero-active-task handoff.
- Why: The implementation and evidence were complete, but users should not
  need historical parity documents to discover the example or distinguish
  proven, fixture-protected, rejected, and deferred behavior.
- When: After the complete P4.5 production matrix and PERF-1 baseline.
- Where: Root `README.md`, `candle-vlm/README.md`, the detailed example
  README, `START_HERE.md`, `STATUS.md`, `PARITY.md`, `TODO.md`, and
  `summary_bank.json`.
- How: Added the exact native/GGUF/MMProj discovery entry, documented the
  crate's no-network and checked-allocation boundary, published the 4x3
  text/vision/dtype matrix, kept future features outside the MVP backlog, and
  routed benchmark code only through parity/CUDA context groups.
- Done when: Public docs agree on one feature-complete MVP release candidate,
  CPU low precision fails early, all advertised production routes are proven,
  deferred work is not a release promise, and TODO has no active MVP item.
  These conditions are met.
- Verification: Relative links pass across all 23 mod-owned Markdown files;
  summary-bank routes pass both PowerShell versions below 256 KiB; the
  141-path mod manifest and WSL `git diff --check` pass.

## 2026-08-12 — Final local MVP gate and status consolidation

- What: Ran the final native Windows source gate, closed the review's exact
  CUDA device/dtype unit matrix, fixed the only mod-owned workspace Clippy
  finding, and reduced `STATUS.md` to current handoff state.
- Why: The release tag must follow a warning-clean, locally proven source tree,
  while completed phase narratives belong in `HISTORY.md`/`PARITY.md` rather
  than the live status document.
- When: After the complete six-route production matrix and isolated PERF-1
  baseline, without rerunning unchanged 1.6B model math.
- Where: The LFM2-VL example tests/benchmark, native Windows workspace gates,
  `STATUS.md`, and external preflight evidence
  `release-closeout-preflight-20260812T025925Z.json`.
- How: Added CUDA-gated assertions for all-CUDA F16 acceptance and BF16/F16
  rejection on either resolved CPU side; used `is_multiple_of(2)` for the
  benchmark median helper; ran the exact workspace Clippy target with
  `PYO3_NO_PYTHON=1` because the unrelated ABI3 binding requires Python 3.13;
  and kept only current truth in status.
- Done when: Formatting, full workspace strict Clippy, affected checks/tests,
  full example tests, CUDA regressions, module/context/manifest/link gates, and
  diff review are green with no active MVP product task. The local source gate
  is complete; remote branch deletion and main/tag publication remain separate
  explicit remote-hygiene steps.
- Verification: Example 36/36; CUDA device/dtype matrix 1/1; transformer 59/59
  plus generation 5/5 and NMS 8/8; VLM 29/29; complete core lanes; CUDA cast
  1/1; CUDA dense-linear 1/1; full workspace Clippy with `-D warnings`;
  module-layout nine wrappers; cross-version summary/preflight smoke; 23-file
  relative-link audit; 141/14/127 mod manifest; and clean `git diff --check`.

## 2026-08-12 — Guarded annotated release-tag publication

- What: Extended the ignored direct-main publication helper with a narrow
  annotated LFM2-VL MVP tag mode and recorded its durable policy.
- Why: The release contract requires an annotated tag, while raw Git or a
  second ad hoc credential path would bypass the existing remote, ancestry,
  cleanliness, and secret-containment checks.
- When: After implementation closeout commit `7601b766` was published and
  verified on `origin/main`.
- Where: `.tools/gitpush.ps1` locally; durable policy in `AGENTS.md`,
  `START_HERE.md`, `DECISIONS.md`, `STATUS.md`, and this history record.
- How: Permit only `lfm2-vl-mvp-X.Y.Z`; require a clean named `main`, exact
  expected HEAD, remote `main` equality, an annotated local tag that peels to
  HEAD, and an absent-or-identical remote tag; push one exact tag ref without
  force and verify both its remote object and peeled commit. Branch deletion
  remains unsupported.
- Done when: Main and tag use one authenticated helper, conflicting or
  lightweight tags fail closed, no unrelated ref can be selected, and the
  remote tag verifies at the final main commit.
- Verification: PowerShell 7/5.1 syntax, guarded main/tag dry runs, exact local
  tag type/peel checks, local documentation/context/manifest gates, and final
  remote-ref verification.

## 2026-08-12 — Final remote hygiene and MVP snapshot

- What: Removed the proven temporary agent branch, reconciled current-state
  documentation, and recreated the annotated MVP tag at final clean `main`.
- Why: The release contract requires no temporary closeout infrastructure and
  requires the remote clean head and immutable tag to identify the same state.
- When: After all implementation, six-route production parity, PERF-1, local
  source gates, release documentation, and exact owner authorization were
  complete.
- Where: Remote branch `agent/lfm2-vl-backlog-closeout`, annotated tag
  `lfm2-vl-mvp-0.1.0`, `STATUS.md`, `FAILURE_LOG.md`, and this history record.
- How: Re-fetched and pinned branch head `52342156`, proved tree `cf30d53a`
  equal to integrated commit `6ea6aef5`, deleted only that branch, retained
  `feat/lfm2-vl-mmproj`, verified the old annotated tag object before its
  approved removal, then fast-forwarded reviewed docs and recreated the same
  annotated tag at exact final `main` without force.
- Done when: The temporary branch and workflow are absent; the historical
  branch remains; TODO has zero active release items; worktree and remote main
  are clean; and the annotated tag peels to exact remote main. These conditions
  are met after final publication.
- Verification: Identity-pinned dry runs, exact approval-phrase guards,
  cross-version summary-bank checks, relative-link and mod-manifest gates,
  staged/committed diff checks, guarded fast-forward main/tag publication, and
  final `ls-remote` equality/absence checks.

## 2026-08-12 — Post-snapshot benchmark and context integrity

- What: Hardened the isolated generation benchmark and reconciled current
  entry-point, backlog, status, and context-bank state after MVP publication.
- Why: A request for two tokens does not guarantee two generated IDs when EOS
  occurs first, so the old lane could report a prefill-only timing as a cached
  decode benchmark. Zero-duration samples could also be labeled stable, and
  `START_HERE.md` still described the already-tagged snapshot as a candidate.
- When: During the first post-snapshot repository-integrity pass.
- Where: The LFM2-VL runner benchmark and tests, example README,
  `START_HERE.md`, `STATUS.md`, `TODO.md`, `HISTORY.md`, `FAILURE_LOG.md`, and
  `summary_bank.json`.
- How: Require the baseline to contain at least two generated IDs before any
  warm-up, accept only positive finite durations, keep the output schema
  unchanged, replace stale release wording, move existing context ownership
  instead of adding an overlapping group. Recheck the ignored pinned Python
  environment outside the managed sandbox after the sandbox denied access to
  its external base interpreter.
- Done when: Early-EOS and zero-duration cases fail explicitly; full example
  and affected library tests, formatting, strict targeted Clippy, import and
  module checks, both summary-bank lanes, script smokes, links, JSON, manifest,
  shell syntax, and diff checks pass; no model process is launched. These
  conditions are met for the Rust/documentation slice.
- Verification: Benchmark regression 1/1; LFM2-VL example 36/36; transformer
  59/59; VLM 29/29; core 21/21; locked/offline affected checks and strict
  example Clippy; nine module wrappers; PowerShell preflight and bounded-owner
  smokes; 23 Markdown documents/50 relative links; nine JSON files; and WSL
  141/14/127 manifest proof. The exact native Windows reference-environment
  verifier passed Python 3.10.11, all 42 locked distributions, and the pinned
  Transformers revision; the complete pytest suite passed 82/82 in 38.80s.

## 2026-08-12 — Hash-pinned fixture checkout portability

- What: Reproduced and fixed Windows checkout-time mutation of deterministic
  fixture text, extended the manifest verifier, and completed a focused
  repository-integrity audit around the affected provenance boundary.
- Why: A clone with `core.autocrlf=true` converted LF JSON to CRLF and changed
  an exact split-MMProj hash. That made a valid repository revision fail its
  own loader on a normal supported Windows configuration.
- When: Post-MVP maintenance at reviewed parent `2a01aaf0`; no product phase,
  model inference, remote ref, or immutable tag changed.
- Where: Root `.gitattributes`, all three committed LFM2-VL fixture families,
  `verify-mod-manifest.sh`, the split fixture README, current state/backlog,
  D-0050, F-0052, `MOD_MANIFEST.md`, and `summary_bank.json`.
- How: Pin fixture JSON/Markdown to LF and safetensors to `-text`; keep runtime
  and manifest hashing exact; dynamically enumerate and validate 10 text plus
  three binary fixtures; reproduce the old bytes in one native clone and prove
  the fix in a second fresh native clone using the same Git setting.
- Done when: Clean Windows checkout bytes and split hashes are exact; malformed
  identity still fails rather than being normalized; exact split tests and the
  broad local source gate pass; the owner-reviewed direct-main release is
  clean locally and remotely; no production stub, broken export, overlapping
  context route, active maintenance task, or temporary proof file remains.
- Verification: Unfixed 524-byte LF to 553-byte CRLF reproduction; fixed 10/10
  LF text and 3/3 `-text` binary inventory; exact split identity and hybrid
  tests; transformer 59/59; VLM 29/29; complete native Windows locked/offline
  workspace tests; strict workspace Clippy with `-D warnings`; current-root
  formatting and affected checks; both summary-bank lanes; nine module-layout
  wrappers; 23-document/50-link, 11-JSON, and 16-Python syntax audits; an
  unknown-extension negative verifier probe followed by a clean positive
  inventory; guarded helper dry run and publication; exact remote-main
  equality; no model load.

## 2026-08-12 — Three-repository Round 1 consumer boundary

- What: Established independent Candle fork overlays and promoted complete
  local LFM2-VL hybrid construction from the example into the public
  `candle-vlm` library.
- Why: EdgeSymbio must consume a stable framework API without copying example
  code, while later SnapFlash-derived diffusion work must remain independently
  reviewable and must not contaminate the immutable LFM2-VL release history.
- When: Before EdgeSymbio dependency pinning or proof-only 450M integration and
  before any shared SDXL LoRA promotion.
- Where: `candle-vlm/src/lfm2_vl/loading.rs`, the LFM2-VL example adapter,
  deterministic loader fixtures, `docs/FORK_OVERLAYS.md`, both overlay
  manifests, the root union verifier, current-state docs, and
  `summary_bank.json`.
- How: Added explicit local-only source/options/result types; retained split,
  direct dense, and native Q8 execution policy; returned exact consumed paths;
  moved all unique hybrid assembly into the library; kept hashing, retained
  handles, resource admission, proof JSON, discovery, and download policy in
  applications. Registered shared overlay paths and made union completeness a
  publication gate while preserving an independently runnable LFM2-VL
  verifier.
- Done when: The example owns no duplicate loader, all three hybrid forms load
  through the public API, generated inputs are byte/hash pinned, LFM2-VL and
  SnapFlash-derived paths are independently attributable, and the complete
  local Candle gate remains green. These conditions are met.
- Verification: Native Windows formatting; VLM 35/35; LFM2-VL example 32/32;
  strict targeted and full-workspace Clippy with `-D warnings`; complete
  locked/offline workspace tests and doc tests; LFM2-VL manifest 150/15/135;
  root overlay union 153 paths/two overlays/five shared paths; summary-bank 23
  groups; exact diff checks. The expanded workspace gate used the installed
  Python 3.13 required by the unrelated ABI3 crate and performed no download,
  model inference, llama.cpp execution, or concurrent large-model work.

## 2026-08-12 — EdgeSymbio Round 2 CPU/F32 consumer acceptance

- What: EdgeSymbio pinned all Candle packages to Round 1 commit
  `c0fb3a9fe098e50d07ec1b749c77015d7bd8d9a5`, added an isolated CLI-only
  LFM2-VL 450M adapter, admitted five exact official/owner fixture files, and
  published the completed consumer at
  `d535a4f56f5a8e06407cb4b8f5be0df7f3121327`.
- Why: A product consumer had to prove the public hybrid loader together with
  retained-file identity, resource leasing, cancellation, evidence, exact
  cache reset, and no hidden product/API exposure.
- When: After Candle Round 1 and before shared SDXL LoRA promotion, CUDA,
  public chat attachments, RAG captioning, or SnapFlash integration.
- Where: EdgeSymbio's backend LFM2-VL adapter and runtime proof, explicit CLI
  registry, exact proof manifest, dependency/lock guards, state docs, pitfall
  ledger, review, and summary bank.
- How: Restricted the proof to CPU/F32, one 256x256 PNG, the official rendered
  prompt, and three generated tokens; ran it inside the 8 GiB/300-second Candle
  Windows Job Object; compared exact token/text/image/span/stop behavior and
  two generations around `clear_cache()`; retained the reference and
  Edge-observed prefill hashes as distinct evidence rather than treating
  independently linked binaries as a bitwise-logit acceptance contract.
- Done when: Exact IDs `[1098, 4646, 5251]`, text `The image features`, one
  whole crop, 64 projected tokens, span `[5,69)`, max-token stop, and exact
  in-process reset replay pass; every PID and lease is released; normal
  text-only/API/Tauri/release surfaces remain unchanged; local and remote main
  are equal. These conditions are met.
- Verification: Corrected release proof exited in 8.510 seconds with 1.111 GiB
  peak Job memory and PID cleanup. Edge's observed prefill hash
  `460fc9d4e2be1ad2687d066faf935455f96124d014f146c753bdfd0e3a803610`
  differed from Candle's reference
  `f84844259d6001d3701df6e3a9602fb9cbc2e6db03e3c27cefab81ca7daec2d7`;
  no source/dependency/feature drift was found, so the numerical cause remains
  unproven and the mismatch is recorded without a bitwise claim. The complete
  local gate passed backend 805, API 208, CLI 115/115, desktop 22, fetch 5,
  Playwright 16, Python 111, and context checks twice. No third model run was
  performed.

## 2026-08-12 — Candle Round 3 three-component SDXL LoRA transaction

- What: Added generic public LoRA parsing, component/target evidence, and one
  rollback-capable mutable transaction across SDXL UNet, text encoder 1, and
  text encoder 2.
- Why: SnapFlash-Server and EdgeSymbio duplicated pair parsing, delta math,
  immutable-base replacement, and rollback. Candle is the reusable owner, but
  application naming, files, licensing, reports, and orchestration must remain
  in the consumers.
- When: After Edge CPU/F32 acceptance and before either consumer's LoRA
  dependency migration or any ControlNet/inpainting promotion.
- Where: `stable_diffusion/lora.rs`, `stable_diffusion/mutable.rs`, their module
  export, the SnapFlash-derived manifest/verifier, overlay registry, decision,
  changelog, current state/backlog, and focused summary-bank route.
- How: Parse every safetensor name into an explicit component and paired
  up/down/alpha record; inject target resolution; validate shapes, devices,
  dtypes, finite values, rank, alpha, strength, target uniqueness, and effect;
  retain independent bases; construct revision-bound plans from base; snapshot
  and revalidate all live targets; apply all writes; roll back in reverse on
  failure; reject revision exhaustion before mutation; require the application
  to retain its exclusive model lease; hash shape plus canonical F32 values
  for base/delta/merged evidence.
- Done when: UNet-only, both text-only, and mixed adapters pass; A -> B is from
  base; clear is exact; failures in components 2 and 3 restore all prior
  writes; malformed, zero, unsupported, duplicate/unmatched, non-finite, and
  stale inputs and revision exhaustion fail closed; BF16 1x1 and evidence
  hashes pass; all local and overlay gates pass. These implementation
  conditions are met.
- Verification: Focused Stable Diffusion 12/12; complete transformer 71/71
  plus 5 generation and 8 NMS tests; strict all-target transformer Clippy;
  independent SnapFlash-derived manifest 8/2/6; root overlay union 157 paths,
  two overlays, five registered shared paths; summary bank 24 groups with a
  72.2 KiB focused LoRA route. The native workspace gate passed with only the
  pre-existing live-HTTP dataset test explicitly excluded; its crate check
  passed, its exact socket denial is F-0053, and strict full-workspace Clippy
  remained green. The blocked probe transferred no network data; no model,
  CUDA workload, Python oracle, llama.cpp process, or production checkpoint was
  loaded.

## 2026-08-12 — SnapFlash-Server Round 4 LoRA reconsumption

- What: Pinned SnapFlash-Server's direct Candle crates to
  `37584ecd2738ba1eb4ec4c1ab218667681f54973`, replaced its duplicate generic
  pair parsing, delta/evidence calculation, and three-`VarMap` transaction with
  Candle's public APIs, and published the consumer checkpoint at
  `6e64320fe26e7c3be91262bc0dac99ce53f4c628`.
- Why: The primary behavior donor had to prove that the generalized framework
  boundary preserved all three SDXL components without importing application
  paths, catalog, license, report, API, or queue policy into Candle.
- How: Kept SnapFlash's safe adapter naming, direct/Kohya target mapping,
  inspection reports, and engine lease; delegated immutable bases,
  base-relative A -> B replacement, canonical hashes, stale-plan detection,
  rollback, and exact clear to Candle. Removed the superseded local generic
  transaction implementation after deterministic parity passed.
- Done when: The lock contains one matching Candle graph; component-scoped
  evidence and base -> A -> B -> base are exact; invalid later components do
  not mutate live state; the complete local gate and guarded direct-main
  publication are green. These conditions are met for the source/runtime
  boundary.
- Verification: Eight LoRA boundary/inspection tests, six transaction tests,
  frontend 42, Node 8, Python 33, layout 930, and Rust 279 passed with one
  intentional live-inpaint artifact test ignored. The complete local integrity
  task exited zero. A live same-seed model replay was truthfully skipped because
  unrelated Python workloads made the host fail the quiet-host admission rule;
  no model, CUDA, or SnapFlash inference process was started.

## 2026-08-12 — EdgeSymbio Round 5 three-component acceptance

- What: Pinned all EdgeSymbio Candle crates and lock graphs to
  `37584ecd2738ba1eb4ec4c1ab218667681f54973`, upgraded the persistent image
  entry from UNet-only mutation to retained UNet, text-encoder-1, and
  text-encoder-2 ownership, and published the consumer checkpoint at
  `633f774a3690df5a8a35b6cac000df4b390316d5`.
- Why: The product consumer needed the same framework transaction while
  preserving its stronger retained-handle, resource-broker, pool-identity,
  artifact-manifest, reviewed-adapter, and lease-through-inference policy.
- How: Bound exact model/adapter handles to resident graph identity, retained
  the model-pool lease through prompt encoding, UNet inference, decode, and
  publication, reported source/resident/peak bytes separately, and kept live
  runtime claims gated from deterministic source proof.
- Done when: Both consumers resolve the same Candle revision, Edge owns no
  duplicate generic LoRA math, all three component seams and resource/pool
  contracts pass, and local/remote `main` are equal. These source-level
  conditions are met.
- Verification: Focused head-swap 14/14, resource reporting 3/3, persistent
  SDXL 2/2, component selection 2/2, and key normalization 4/4 passed; the
  canonical gate passed backend 823, source guard 3, API 208, both CLI suites
  115, desktop 22, fetch 5, browser 16, and Python 111. No live model or CUDA
  run was claimed: the available generic Job wrapper did not yet satisfy the
  current three-component timeout/memory/PID evidence contract.

## 2026-08-13 — SnapFlash-Server Round 6 bounded runtime publication

- What: Published SnapFlash's single-owner generation boundary, immutable
  retained model revisions, strict image/body admission, cancellation and
  manifest-last completion arbitration, whole-record queue retention, and
  Windows path authority. The runtime implementation is
  `d66c1c35158aca7b37e6e1d82e527334b209d93a`; the later docs-only publication
  record advanced clean `main` to
  `b83db70ba4027535e4e55f6509e6011feeead850`.
- Why: A shape-correct framework hook is insufficient if large request/result
  bytes, model identity, engine mutation, cancellation, and output publication
  can escape different owners or produce a failed queue record after a
  completion manifest becomes visible.
- How: Kept exact retained base/LoRA/ControlNet revisions inside the admitted
  blocking owner; decoded and preflighted images before graph mutation; tied
  the process-wide HTTP body permit to the materialized buffer; capped every
  retained request/result field and terminal error; moved queue work without
  deep-copying its payload; made TTL/byte cleanup independent; preserved the
  required base64 image wire; rejected derived structured prompts before
  admission; and recorded the intentional lightweight default queue-summary
  response shape.
- Done when: Direct, queued, and inpaint paths share one bounded owner;
  cancellation cannot win after commit ownership; manifest-last output,
  retained identities, panic quarantine, rollback, rooted Windows paths, body
  lifetime, queue byte limits, and compatibility fixtures pass; guarded
  direct-main publication leaves local and remote refs equal. These Round 6
  Windows-product conditions are met. Unix/WSL hostile-directory authority
  remains a separate SnapFlash backlog item rather than an inflated claim.
- Verification: The complete local no-GPU aggregate passed frontend 42/42,
  Node 8/8, tooling 33, layout 925/0, and Rust 353 with one intentional
  asset-gated inpaint proof skipped. The post-publication audit correction then
  passed queue 43/43 and body-budget 5/5 independently, strict Clippy, docs,
  links, summary/context freshness, diff/secret scope, exact staging, guarded
  fast-forward pushes, and clean local/remote equality. No production model,
  CUDA, network install, hosted runner, PR, or secret inspection was used.

## 2026-08-13 — Candle Round 7 exact additional-residual admission

- What: Hardened the existing Stable Diffusion UNet ControlNet hook and
  published it at `95ac9ff815fbac4f252b4ef6780b5e4a7843f328` after SnapFlash
  Round 6 supplied its exact runtime and proof-record identities.
- Why: The hook previously depended on zip/add behavior that could accept the
  wrong inventory until a late failure, permit broadcasting, or panic after a
  caller supplied a stale non-SDXL residual count. Candle needed a generic
  tensor contract without importing application ControlNet, queue, path, or
  resource policy.
- How: Derived the exact skip inventory with checked arithmetic from the UNet
  block/layer configuration; validated the complete down inventory before any
  full-sized sum; required exact shape, dtype, and device for every down and
  mid residual; retained the public signature, ordering, and `None` fast path;
  and added deterministic short/long/broadcast/dtype/mid/zero regressions.
- Done when: SDXL's three blocks by two layers require exactly nine down
  residuals; malformed tensors fail with controlled errors before addition;
  `None` and exact zero residuals preserve the baseline; both overlay manifests
  and their union are exact; direct-main publication is a reviewed
  fast-forward. These structural Round 7 conditions are met. Numerical
  ControlNet conditioning remains INT-5 rather than an inferred claim.
- Verification: Focused residual tests passed 6/6; the full transformer crate
  passed 77/77 library, 5/5 generation, and 8/8 NMS tests; required crate
  checks, targeted and complete strict Clippy, and the model-free workspace
  tests passed with only the recorded network-backed dataset owner excluded.
  The final lightweight replay passed format, 6/6, summary bank 25 groups,
  module layout, preflight smoke, manifests 150/15/135 and 9/3/6, overlay union
  158/two/five, diff review, exact 11-path staging, guarded helper publication,
  and remote equality. No model, CUDA, llama.cpp, hosted runner, PR, or secret
  inspection was used.

## 2026-08-13 — INT-5A fail-closed admission and Candle INT-5B `text_time`

- What: SnapFlash-Server first published fail-closed official-style
  ControlNet admission at `9bc58ccaef77e7ceac0ab4e75a1a4c93acc1cdff`.
  Candle then added the generic opt-in SDXL pooled-text/time-ID addition
  embedding and one structured UNet conditioning route while retaining every
  existing constructor and forward signature, published at
  `ba1e8acc142c4683995e4cdbc8b1d933c81e96c6`.
- Why: Official SDXL ControlNet inventories require cross-attention and
  `text_time`; accepting them into the previous context-free graph would be a
  false compatibility claim. Candle's base UNet also needed the same
  addition before SnapFlash could implement the faithful graph in INT-5C.
- How: Locked two bounded Diffusers `v0.39.0` source blobs at commit
  `a3608b512ed7248499a44c61d954965ed9bdae4d`; projected flattened time IDs,
  concatenated their per-batch result with pooled text, loaded
  `add_embedding.linear_{1,2}`, and added the projection to the scalar
  timestep embedding. Checked dimension derivation and exact tensor contracts
  fail before convolution. The public `StableDiffusionConfig` VarBuilder route
  lets retained-buffer consumers opt in without duplicating its private UNet
  topology. Non-F32 conditioning fails closed until cast-order parity. Empty
  UNet blocks and arithmetic overflow now return errors instead of indexing or
  wrapping.
- Done when: Official 1280 + six-by-256 -> 2816 dimensions, pooled/time
  influence, malformed rank/batch/width/count/dtype, missing/unexpected
  conditioning, device mismatch, non-F32 input, empty blocks, combined
  conditioning/residual behavior, legacy structured/default equality, and
  the pre-existing residual contract pass deterministic CPU-F32 tests. The
  complete overlay and workspace gate is green and recorded in `STATUS.md`.
- Boundary: No checkpoint, production weight, Python oracle, CUDA workload,
  llama.cpp process, CLIP2 projection, application time-ID policy, or
  ControlNet graph was added or run. Those latter graph inputs remain INT-5C;
  numerical differential proof remains INT-5D.

## 2026-08-13 — Candle INT-5B.1 lower-precision timestep cast order

- What: Removed the conservative F32-only SDXL `text_time` boundary while
  preserving the reference's F32 sinusoidal projection semantics, published
  at `aed7f062bbfb825675efaf21c98029983312d336`.
- Why: SnapFlash's product CUDA runtime uses F16. Repinning INT-5C to the
  prior checkpoint would either fail closed or tempt an application-owned
  duplicate/F32-UNet workaround with avoidable VRAM risk.
- How: Base timesteps now project in F32 and cast immediately before the
  learned base embedding. Addition time IDs project in F32, concatenate with
  pooled text in F32, and cast only before `add_embedding`. F32, F16, and BF16
  model tensors are accepted; other dtypes fail before graph execution.
- Done when: The native Windows CPU gate passes 29 focused tests, the full
  transformer crate passes 88/88 library plus 5/5 generation and 8/8 NMS,
  affected crate checks and strict transformer Clippy pass, F16 executes the
  complete tiny configured UNet, and BF16 reaches the learned MLP boundary in
  BF16 without claiming an unavailable Windows CPU BF16 matmul kernel. The
  cached workspace excluding the network-backed dataset and unavailable
  Python-3.13 binding test crates passes, and complete-workspace strict Clippy
  passes with PyO3's supported no-interpreter mode. These implementation
  conditions and guarded direct-main publication are complete.
- Boundary: No CUDA, production checkpoint, Python oracle, network, model
  process, or llama.cpp workload ran. INT-5C/D remain application integration
  and differential-parity work.

## 2026-08-13 — SnapFlash INT-5C/D faithful ControlNet parity

- What: SnapFlash-Server repinned Candle
  `aed7f062bbfb825675efaf21c98029983312d336`, replaced its context-free
  ControlNet approximation with the exact supported cross-attention and
  `text_time` graph, added CLIP2 EOS pooling/projection and six SDXL time IDs,
  and published the combined INT-5C/D result at
  `b90f7c6bb76f1d73c70cd69e483fdfb1278de4ca`.
- Why: Exact tensor names and nine residual shapes did not prove numerical
  conditioning or correct classifier-free guidance. Both the ControlNet and
  public Candle UNet needed the same pooled/text/time context, with positive
  and negative branches evaluated independently.
- How: Retained config-plus-weight revisions drive strict official topology;
  a pinned Diffusers `v0.38.0` test-only oracle supplies 260 ControlNet and 496
  UNet tensors plus every nine-down/mid/final expected tensor; production
  admission remains strict and separate from the tiny fixture seam.
- Done when: Scale 0/0.5/1, two contexts, all residuals, mid, final controlled
  UNet output, exact discrete timing, malformed topology, revision rollback,
  and intentional perturbation failure pass. The SnapFlash no-model aggregate
  passed, then installed Canny and Depth each passed a separate owned CUDA F16
  same-seed run with non-inert output, no severe clipping, and complete process
  and GPU release. Those conditions are met; absent OpenPose/Scribble/Normal
  assets remain separate application gates.
- Boundary: Candle owns generic UNet conditioning and residual admission;
  SnapFlash owns the ControlNet graph, retained revisions, application policy,
  fixtures, and live proof. No application code was copied into Candle.

## 2026-08-13 — REL-8 downstream later-component rollback proof

- What: Candle published a non-default `test-utils` feature with a public
  named-component fault seam at
  `1660f9fca8d6c8eb70937791e796203527f7be26`; SnapFlash repinned its exact
  six-package graph and published the consumer result at
  `a6eaffb3f4ffdc465192dd293c61ed0ae7a4ca95`.
- Why: Candle's private tests covered late live-write rollback, but the
  application could not independently exercise that path without copying
  framework transaction logic.
- How: The hook rejects an unplanned component before mutation and otherwise
  routes into Candle's normal snapshot/write/rollback implementation.
  SnapFlash enables it only as a dev dependency and drives text encoder 1 and
  text encoder 2 failures through `LoraHeadSwapState`.
- Done when: Candle's external tests pass 2/2, its internal transaction tests
  pass 9/9, the full Candle workspace gate is green, SnapFlash `head_swap`
  passes 7/7, its no-model aggregate passes 414/1, and both `main` branches are
  clean and remotely equal. Those conditions are met without model, CUDA, live
  inference, hosted CI, secret inspection, or duplicate transaction code.
- Follow-up: SnapFlash queued inpainting was subsequently completed and
  published at `aa7f0a5059d9a03838f3229671b68930156d8cb8`; no new Candle primitive was
  required.

## 2026-08-13 — Public hybrid metadata preflight hardened

- What: The public hybrid loader now reads the tokenizer through a 512 MiB
  ceiling and optional processor config through a 16 MiB ceiling, then parses
  both before opening the text GGUF or MMProj payload.
- Why: The previous order could load a large quantized text model before
  reporting malformed or oversized local metadata.
- How: One exact-size bounded reader owns open, size validation, fallible
  allocation, complete-read, and concurrent-growth checks. The tokenizer now
  uses `Tokenizer::from_bytes`, eliminating the separate unbounded path read.
- Done when: malformed tokenizer and processor fixtures fail before deliberately
  missing model paths, exact limits pass, one-byte-over limits fail, and the
  existing split, direct dense, and direct Q8 construction fixtures remain
  green. The focused loader suite passes 8/8, the full `candle-vlm` suite passes
  37/37, the public example passes 32/32, affected checks and warnings-denied
  Clippy pass, and the cached workspace suite excluding only the documented
  network/Python lanes passes without failures. Both overlay manifests, their
  union, the 24-group summary bank, module layout, formatting, and diff checks
  are green. No model, CUDA, network, Python oracle, or llama.cpp workload ran.

## 2026-08-13 — Unsupported stable-diffusion flash attention fails safely

- What: A stable-diffusion build without the `flash-attn` feature now returns a
  controlled error if a caller requests that path instead of reaching
  `unimplemented!()` during forward execution.
- Why: The public configuration accepted the runtime choice, so an unsupported
  build/runtime pairing could panic on caller-controlled policy.
- Where: `candle-transformers/src/models/stable_diffusion/attention.rs`, owned
  by the SnapFlash-derived Candle overlay for this focused safety change.
- How: The feature-disabled helper now uses `candle::bail!`, mirroring the
  already-proven LFM2 behavior, with one no-feature regression.
- Done when: the focused regression passes, the complete transformer crate
  passes 89/89 library tests plus integration/doc lanes, strict transformer
  Clippy passes, and the selected native workspace suite remains green. Those
  conditions are met; no flash-attention kernel, CUDA, or model was loaded.
- Release: both error-boundary fixes and their reviewed proof/state updates are
  committed at `1877c8500f4f07f0e4851103cf9cfc54d98c411f`; a documentation-only
  successor records the cleared active-work boundary before guarded push.

## 2026-08-13 — Combined-overlay 0.2.0 reproducibility closeout

- What: Tracked the root Cargo lock, pinned Rust 1.97.1 with Clippy/Rustfmt,
  pinned every portability-workflow action to an exact commit, required locked
  workflow commands, froze the combined release contract, and registered the
  shared release inputs in both overlay manifests and their union.
- Why: A maintained framework fork consumed by exact downstream revisions
  needs a reconstructible compiler and dependency graph. Floating toolchain
  drift had already introduced a new warnings-denied lint without a source
  behavior change.
- How: Generated the root lock offline from the cached graph, recorded its
  SHA-256, replaced the equivalent LoRA name sort with `sort_by_key`, updated
  the manifest/context verifiers, and kept hosted CI explicitly non-authoritative.
- Done when: Formatting, focused LoRA tests, transformer/VLM/example suites,
  rollback tests, selected workspace tests, complete cached workspace check and
  warnings-denied all-target Clippy, summary/layout, both overlay manifests,
  their union, and diff checks pass. Those local conditions are met at parent
  `dca9849584e377cebc1da40de966d050733f3bbf` with lock SHA-256
  `9b7aa15899ae8acf7b1a09b951ddba2f16462137eee2fed0db863a9d84707175`.
- Boundary: No model, CUDA workload, network acquisition, hosted runner,
  commit, push, tag, release, or repository-rule mutation occurred. Immutable
  publication remains an explicit owner-authorized follow-up.

## 2026-08-13 — Combined-overlay external identity gate

- Added `scripts/release/write-candle-overlays-receipt.ps1` as the final
  fail-closed identity gate after owner-authorized branch and annotated-tag
  publication. It requires a clean expected `main` commit/tree, exact local/remote
  branch and tag objects, the unchanged historical MVP tag, pinned Windows
  Rust/Cargo versions, the root lock hash, and all three overlay verifiers.
- The receipt is path-free, written atomically to an existing directory outside
  the repository, and never overwrites an existing file. It records the commit,
  tree, public refs, input hashes, toolchain, and 156/20/167 inventories without
  claiming hosted CI or model execution.
- Corrected the ignored owner publisher's tag allowlist so it can publish the
  frozen `candle-overlays-mvp-*` namespace while retaining the existing
  `lfm2-vl-mvp-*` namespace. No token was read and no network, commit, push,
  tag, release, or repository-rule mutation occurred.
- PowerShell 7 and 5.1 parsing passed. Windows PowerShell 5.1 exercised the
  real dirty-tree refusal and no-BOM writer and emitted no receipt. Both
  overlay manifests, the 167/2/13 union, summary bank, module layout,
  formatting, and WSL diff checks passed.
- Added a hermetic no-network suite that drives the full successful receipt
  path with process-local command doubles, validates every retained identity
  and path-free field, rejects overwrite before Git inspection, rejects a
  remote-main mismatch without output, and proves temporary cleanup. The
  production script remains fail-closed and has no dependency-injection flag.

## 2026-08-13 — Repository integrity and state consolidation

- What: Reviewed the complete owned overlay and repository state, consolidated
  current truth into `STATUS.md`, shortened duplicated orientation and lineage
  prose, added a root fork entry point, and reorganized `summary_bank.json`
  into 30 bounded feature, issue, and workflow groups.
- Why: Release-closeout evidence had accumulated in several progress files,
  while the active linked-worktree boundary and newly found upstream runtime
  hazards were either mixed with historical work or not independently routed.
- How: Archived the completed Gknome route with a required archive note, added
  focused linked-worktree, VAE, runtime-stub, and safetensors issue groups,
  enforced archive-note presence in the verifier, removed a false nonexistent
  safetensors-test route, and kept every group below the 256 KiB context cap.
  Shared Q8 MMProj policy validation now has one helper used at parse and
  runtime resolution boundaries; its regression also covers manually mutated
  argument states. A stale attention TODO now documents the real contiguous
  layout invariant.
- Audit result: No broken owned Rust import/export, production LFM2-VL stub,
  incomplete release feature, unsafe run-timing sequence, or untracked model
  dependency was found. Externally reachable upstream panic/stub families are
  retained as separately scoped post-release tasks with What/Why/When/Where/
  How/Done-when/Verification contracts. This includes separately routed core
  integer-unary/dummy-backend panics and accepted unsupported example modes;
  generic optimization comments and test-only sentinels were not promoted
  without a measured production trigger.
- Verification: The LFM2-VL example passed 32/32, focused LoRA parsing passed
  3/3, disabled-feature attention passed 1/1, release-receipt tests passed
  22/22 in each PowerShell engine, format/check/strict-Clippy passed, and the
  selected offline workspace unit/integration/doc suite passed excluding only
  `candle-datasets` and `candle-pyo3`. Both excluded crates remain covered by
  workspace check and Clippy. Summary-bank validation passed in both
  PowerShell engines at 30 groups and 127.1 KiB default context; module layout,
  Markdown targets across 18/18 state files, both manifests, the 167-path
  union, and diff checks passed.
- Environment boundary: Production model/cache inputs were intentionally
  absent after operator cleanup, `candle-datasets` requires live HTTP, and
  `candle-pyo3` tests require a Python 3.13 import library unavailable in the
  cleaned environment. No download, model/CUDA replay, hosted CI, tag, release,
  ruleset mutation, or secret inspection was used.

## 2026-08-13 — Combined-overlay source checkpoint published to main

- What: Committed the reviewed release-closeout and integrity candidate as
  `e2c6565d2970de7a9e507b7759a608d3a2c827e7` (tree
  `18c1600fe0278754c697c83cbc6113cb69ab39bc`), replayed the local gate from
  that clean exact head, and published it directly to `Shoozes/candle:main`.
- Verification: Clean-head format, locked offline workspace check, strict
  all-target Clippy, selected workspace unit/integration/doc tests, LFM2-VL
  32/32, LoRA 3/3, attention 1/1, summary/layout, 22/22 receipt assertions in
  each PowerShell engine, both manifests, and the 167-path union passed. The
  guarded publisher dry run proved a one-commit fast forward, then the real
  push verified remote `main` at the exact commit.
- Boundary: The helper owned credential handling; no secret was inspected or
  staged. No PR, force push, hosted CI, model/CUDA run, tag, release, or
  repository-rule mutation occurred. This state-record update is the
  documentation-only fast-forward successor.

## 2026-10-08 d1 CPU/CUDA

120 study forwards; [API, qualification and proof](D1.md).

## 2026-10-08 d1 review and scoped cleanup

Three findings closed; 499 Rust tests, six receipt controls and 120 retained
typed-answer replays pass. [Cleanup proof and next handoff](D1.md#review-and-scoped-cleanup).

## 2026-10-08 d1 publication closeout

The owner requested paired Closeout and Publish for the reviewed reusable d1
batch. Before mutation, all 65 task hashes matched the sealed cleanup receipt,
the index was empty and a fresh fetch showed local/remote `main` equal at
`313a1cd9166b8db5abfb9420d0780ac1f7fd925f`. The pinned prompt baseline passed.
Closeout updates the five affected documentation records and preserves all
numerical source and prior proof. Its staged-byte audit caught CRLF in three
authored d1 JSON fixtures, hidden by Windows grep text mode. The raw-byte grep
guard and native fixture-identity regression reproduced that failure; LF repair
and corrected manifest/policy hashes then passed all 14 focused d1 tests with
one explicit ignore. Parsed tokenizer/resize and golden case data are unchanged.
Its named-file staging review and native clean-head gate precede the guarded
exact fast-forward push.

The successful publication identity is defined by the helper's
`artifacts/publication/last-push.json`, retained with the independent source
binding and closure result in `artifacts/lfm2-d1/20261008-closeout-publish-p1/`.
Credentials remain helper-owned. Referenced evidence, the approved local
reference environment and rebuildable caches are retained; this closeout owns
no service or production model Job and performs no repository/evidence deletion.
At this closeout, GenEye pin/lock/package adoption remained the next bounded
consumer task; see the following entry for its disposition.

## 2026-10-09 GenEye d1 consumer adoption

GenEye published its scoped worker integration at `48bf4de746ebbfe4226cb8bb79fd37e3c8e96e4e`, pinned to Candle `3300bef20be161e63816b8820c845264acb1942d`. The producer compatibility review closed its P2 finding. Under its 44-request allowance, the consumer produced 20/20 accepted study results on each device; the original CPU batch retained a failed terminal stop after outputs completed, with separate cleanup checks passing. GenEye's existing LTS remains unchanged; release qualification is still GenEye-owned. Measurements, terminal limitations and receipts are recorded in [D1.md](D1.md#consumer-handoff) and `D:\GenEye-evidence\candle-d1-adoption-20261009`.

---
## 2026-10-09 d1 admission and readout cleanup

The read-only review/recheck observed clean `main` at
`e87dffea82fef39fe4f41096575762bbc1720162`; no intervening implementation fixes
had landed. The scoped cleanup validates d1 limits/devices before file loading,
adds explicit bounded GGUF inspection ceilings with preserved defaults, and
removes redundant vocabulary normalization/copying from alias readout. Original
model/kernel math, Q8/source-floating storage, session behavior and production
receipts remain unchanged. Finite F32 extremes and unselected nonfinite logits
have regressions; existing question/golden/partial-failure tests remain green.

Rust 1.97.1/MSVC release readout timing uses six three-alias groups, three warm-ups
and five samples of 100 calls. At 128,000 entries, the CPU median changes from
400.830 to 31.512 microseconds, with ranges 363.593–414.497 and 30.628–32.524.
The baseline adds only the ignored benchmark to the published primitive;
this is not end-to-end or CUDA timing and performs no model forward.
Native replay of all 120 retained CPU/CUDA vectors has maximum
probability/derived-score error `2.4232748696562112e-8` under the existing `1e-6`
bound, with unchanged selections and boolean thresholds. Old receipts are not
rewritten or relabeled.

All following commands ran locally with exit 0:

- `cargo test --release --locked --offline -j 2 -p candle-transformers --lib models::lfm2_d1 -- --include-ignored --test-threads=1 --nocapture`: baseline three and final five tensor/benchmark tests pass.
- `cargo test --release --locked --offline -j 2 -p candle-vlm --lib lfm2_d1 -- --nocapture`: 15 pass, two explicit ignores.
- With `CANDLE_D1_READOUT_ROOT=C:\DevStuff\candle\artifacts\lfm2-d1\20261008-implementation`, `cargo test --release --locked --offline -j 2 -p candle-vlm --lib d1_retained_readout_matches_published_answers -- --ignored --nocapture`: one replay passes, 120 vectors, zero model forwards.
- `.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider tools/lfm2_vl/reference`: 100 pass in the pinned Python 3.10.11 environment.
- `python -B tools/lfm2_vl/d1/test_verify_run.py -v`: six receipt controls pass.
- `python -B tools/lfm2_vl/reference/inspect_gguf_header.py C:\DevStuff\GenEye\runtime-data\models\d1-3b-q8\d1-3B-Q8_0.gguf --full-file --max-header-bytes 16777216 --max-array-elements 524288 --summary-only`: the retained 266-tensor file has the matching extent and zero payload reads. The earlier 131,072 ceiling correctly refused its 293,320-entry merge array; no hard ceiling was weakened.
- `cargo test --locked --offline -j 2 -p candle-transformers --features cuda --lib d1_cuda_readout_matches_cpu_and_checks_unselected_logits -- --nocapture`: one native CUDA component test passes.
- `cargo clippy --locked --offline -j 2 -p candle-vlm --lib -p candle-examples --example lfm2-d1 --features cuda -- -D warnings`: passes; CUDA keeps the existing MSVC `LNK4098` warning.
- `pwsh -NoProfile -File .tools/verify-before-push.ps1`: format, maintained library/four-example checks, strict CPU Clippy, 503 Rust tests/ten explicit ignores, six receipt controls, module layout, Summary Bank, overlay union and whitespace pass. This invokes no publisher.

The d1 context route reached 255.2 KiB under its 256 KiB ceiling. Offline
oracle/export tooling now has a focused parity route; runtime/contract/test
paths remain in the feature route (217.5 KiB); the parity route is 61.1 KiB.
The Summary Bank, mod-manifest and overlay verifiers passed after this split.
Duplicate d1 decision numbering was corrected to D-0071/D-0072; older LoRA and
convolution entries and frozen receipts retain their identities. TODO puts strict CUDA prefill work first,
then CPU one-row scheduling and selected optional loading modes. GenEye retains
its own LTS/product acceptance; the real-adapter contract remains conditional.
All task test/compiler processes exited. Reused build/reference caches and
referenced production evidence are retained. No production models were run,
weights downloaded or owner files deleted. No staging, commits, branch changes
or publication occurred. The cleanup remains an unpublished local candidate.

---
## 2026-10-09 d1 CUDA prefill investigation and local implementation

The selected first TODO starts at `e87dffea82fef39fe4f41096575762bbc1720162`
with the preceding admission/readout cleanup preserved. Four-row native Q8/F32
CUDA reuse, opt-in synchronized phase timing and CUDA F32 causal tap-wise
convolution are implemented locally. No publication or consumer checkout edit
occurred. The revised model-performance Done When gate is complete locally
under its separately approved fresh 72-forward allowance.

The first explicitly approved allowance completed 44 requests, 132 language and
ten vision forwards, with zero output tokens/retries. Its baseline study and
first candidate each completed 20/20 cases. All 60 CUDA candidate logits equal
baseline exactly; retained CPU maximum error is `2.765655517578125e-5` under
`0.02`, feature cosine is `0.999999999989375` above `0.9999`, and independent
readout error is `1.3877787807814457e-16` under `1e-6`. Choices, boolean thresholds
and quality counts remain unchanged. Qualification/profile calls are separate
from study counts. All four Jobs exited 0, verified PID release and stayed below
16 GiB; the largest peak was 6,467,903,488 bytes.

The four-row-only candidate does not establish a whole-request improvement:
warm corpus medians are 6,452.3081/7,583.1928 ms, while paired medians disagree.
Synchronized profiling found about 1,800 ms per language prefill and about
0.1 ms per answer readout. The generic grouped convolution dispatches separately
per hidden channel. The revised internal quantized-LFM2 CUDA F32 path batches
causal taps across channels, preserving CPU/non-F32/single-token behavior and
causal cache history. Its authored 2,048-channel/256-position/three-tap median
changes from 81.9567 to 0.0922 ms; this is component proof only.

Current-task commands executed locally with exit 0:

- `cargo test --release --locked --offline -j 2 -p candle-core --features cuda --lib native_q8 -- --include-ignored --test-threads=1 --nocapture`: four tests including an explicit benchmark. Multi-row medians change from 0.679850/1.972080/0.216480 to 0.355770/1.133000/0.127200 ms; one-row medians are 0.317690/0.315000 ms.
- `cargo test --locked --offline -j 2 -p candle-vlm --lib lfm2_d1`: 16 pass, two external-evidence ignores.
- `cargo test --locked --offline -j 2 -p candle-vlm --features cuda --lib d1_cuda -- --nocapture`: two session/profiling tests pass, including optional images, cancellation, observer failure and recovery.
- `pwsh -NoProfile -File artifacts/lfm2-d1/20261009-cuda-performance/run-proof.ps1`: the approved four bounded Jobs and source-bound parity/readout replay pass. Its allowance is consumed and closed.
- `pwsh -NoProfile -File artifacts/lfm2-d1/20261009-cuda-performance/run-final-proof-v2.ps1`: the final qualification, study and profile pass under the fresh 72-forward allowance. The initial `run-final-proof.ps1` exited 1 because PowerShell's automatic `$input` variable erased the request filename; its child failed before request reading or model admission. The separate failure/Job receipt is retained with zero model forwards; the corrected first model attempt retains a fresh output root.
- `cargo test --locked --offline -j 2 -p candle-transformers --lib causal_depthwise_cpu -- --nocapture`: authored CPU grouped-reference comparison passes before CUDA proof.
- `cargo test --release --locked --offline -j 2 -p candle-transformers --features cuda --lib causal_depthwise -- --include-ignored --test-threads=1 --nocapture`: three reference/timing tests pass.
- `cargo test --locked --offline -j 2 -p candle-transformers --features cuda --lib cached_cuda_forward_keeps_short_convolution_history -- --nocapture`: one chunk-history regression passes.
- `cargo clippy --locked --offline -j 2 -p candle-vlm --lib -p candle-examples --example lfm2-d1 --features cuda -- -D warnings`: final source passes.
- `cargo build --release --locked --offline -j 2 -p candle-examples --example lfm2-d1 --features cuda`: final candidate builds; existing MSVC LNK4098 remains.
- `pwsh -NoProfile -File .tools/verify-before-push.ps1`: formatting, maintained library/four-example checks, strict CPU Clippy, 505 Rust tests/ten explicit ignores, six typed receipt controls, module layout, Summary Bank, overlay union and whitespace pass. No publisher is invoked.
- `pwsh -NoProfile -File scripts/lfm2-vl/verify-summary-bank.ps1`, `bash scripts/lfm2-vl/verify-mod-manifest.sh`, `bash scripts/verify-fork-overlays.sh` and `git diff --check`: final documentation/routes/inventory pass. The mod-manifest verifier initially refused the new 183 additions against its old 181 guard; the explicit guard was updated for the two registered modules without relaxing its exact inventory requirement.

The final standalone study completes 20/20 cases with 60 language/four vision
forwards. Warm median changes from 6,452.3081 to 687.7071 ms (89.34% reduction,
about 9.4 times faster); paired warm timing agrees at 89.43%. Text/image medians
change from 6,383.3404/6,814.3017 to 671.4360/1,143.5240 ms; loading remains
about 2.8 seconds. Comparisons use unprofiled identical sequential inputs and
include trace writing; diagnostics include synchronization/first-request effects.
No GenEye worker/package latency claim follows. Final CPU/CUDA last-logit error
is `2.574920654296875e-5`, projected-feature cosine `0.999999999989375`, and
readout error `1.1102230246251565e-16`, all within the original frozen bounds.
Final CUDA versus baseline logit/probability errors are
`1.621246337890625e-5`/`9.306214628912457e-7`. Choices, boolean thresholds and
13/14/10 study quality counts are unchanged; there is no quality threshold.

Both allowances are now closed: 68 admitted requests, 204 language/16 vision
forwards, zero output tokens/model retries. Three studies total 180 language
forwards; qualification and profile calls each total 12. Seven model Jobs exit
0 and verify release; maximum peak is 6,543,790,080 bytes below 16 GiB. The
separate setup-failure Job also verifies release and consumed no model work.
All test/build/verifier processes exited. Final observed GPU memory is 932 MiB;
no owned model process remains. Prior optional WSL proof is not replayed here.

Proof uses `artifacts/lfm2-d1/20261009-cuda-performance/` with its allowance,
source/runtime identities, actual run reports, component logs, `measurements.json`,
`final-measurements.json`, `final-execution-source.json`
and Job release receipts. Existing frozen inputs, CPU traces, baseline executable
and reference environment are reused at their original identities. Current model
weights were not downloaded or copied. Referenced evidence and caches remain;
no deletion, staging, commit, branch/worktree change or publication occurred.
TODO removes the completed CUDA gate and keeps CPU one-row scheduling and
optional loading as separate priorities. Source publication and GenEye adoption
remain separately authorized stages. The new timing/convolution modules are
registered; the local LFM inventory is 203 paths and the overlay union is 273.

---
## 2026-10-09 d1 closeout and guarded publication

The owner paired Closeout and Publish for the verified admission/readout and
CUDA prefill batch. Native `main` and freshly fetched `origin/main` both started
at `e87dffea82fef39fe4f41096575762bbc1720162`, with an empty index and no outgoing
commits. The explicit 25-path allowlist contains only this task's source, tests,
documentation, context routes and inventory verifier; prior owner changes are
preserved. No branch/worktree transfer or history rewrite is needed.

Fresh closeout runs
`cargo test --locked --offline -j 2 -p candle-transformers --lib models::lfm2_d1`
(four passed, one explicit benchmark ignore) and
`.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider tools/lfm2_vl/reference/test_gguf_header.py`
(22 passed), both exit 0. The measured runtime/reference source matches all
44 selected hashes, and nine retained proof references match their digests and
sizes. All eight recorded Job PIDs remain absent. Model/component proof is reused
at its original source/input identities; no new model call or consumed allowance
is reopened. Repository routes, module ownership, exact inventory and whitespace
are verified before named-file staging.

The reviewed commit is published through `.tools/gitpush.ps1 -Yes`. The helper
owns authentication, runs the required locked/offline native gate on the clean
commit, checks its unchanged tree and remote ancestry, and pushes that exact
commit to `Shoozes/candle` main. Successful commit/tree/remote-tip and gate outcome
are defined by `artifacts/publication/last-push.json`, retained with the independent
current-source binding and closeout result in
`artifacts/lfm2-d1/20261009-d1-closeout-publish/`. Original model receipts remain
unchanged. Publication is progress preservation, not GenEye package/LTS acceptance
or release-tag creation.

This closeout owns no service or model Job. Its test/verifier processes are
synchronous and exit; referenced model proof, the pinned reference environment
and reusable build caches remain deliberately retained. No owner file or evidence
is deleted, and no production weight is copied or downloaded. CPU one-row
projection and optional loading remain the next independent TODO batches;
GenEye's adoption of this published source remains separately owned.

---
AI-edited: 2026-11-03 | agent=Codex/root | task=upstream-sync-publish | change=retain scoped source delivery independently from platform and consumer acceptance
AI-edited: 2026-12-01 | agent=Codex/root | task=context-delivery-replay | change=record pinned inputs, measured controls, and replay command
