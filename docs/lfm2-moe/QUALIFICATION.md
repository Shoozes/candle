# LFM2-MoE qualification

## Held Q4 production qualification

This protocol is inert. It authorizes no execution, installation, activation,
package assembly, publication or consumer repin. A fresh exact owner grant and
quiet/resource admission are required before its one finite attempt.

`tests/fixtures/lfm2_moe_tiny/qualification_inputs.json` freezes two authored
prompts and eight teacher-forced positions each before any production run.
Its token IDs come from the locked official tokenizer. Fixed logit probe IDs
allow finite difference reporting alongside exact next-token selections.
No generated captions or loading-only result can satisfy acceptance.

The first packet covers Candle parity only, in this order: pinned llama.cpp CPU,
Candle CPU, then Candle RTX 4090. Each lane uses both prompts, batch/chunk 128,
context 12,288 and the same existing Q4_K_M artifact. There are six finite child
loads and 48 teacher-forced observations total, eight per child. Each child has
a 180-second ceiling and a 32 GiB Windows Job cap; the packet has a 900-second
wall-clock ceiling. CPU uses two threads. CUDA graphs stay disabled in the
reference launcher. No timeout or application default is changed.

Before every child, require no foreign large-model or build workload, at least
40 GiB available host physical memory and commit headroom, and (for CUDA) at
least 18 GiB dedicated GPU free. These are initial conservative admission bounds;
they can refuse this packet and cannot be relaxed within its attempt. Measure
actual peaks and post-exit memory, not just PID absence. The existing bounded
Windows launcher creates children suspended, assigns the kill-on-close Job,
then resumes them; retain terminal and cleanup evidence for each child.

Stop the entire packet on admission failure, nonzero exit, timeout, cleanup
failure, nonfinite/incorrect logit shape or any teacher-forced top-1 mismatch.
Do not retry, change prompts/positions, relax limits or add probes in that
attempt. `tools/lfm2_moe/compare_probes.py` requires `--inputs` pointing to the
frozen qualification manifest and `--case` naming one exact case. It checks the
locked reference revision, exact prompt/probe IDs, every frozen position and
the complete frozen continuation reported by both engines before comparing
selections and recording maximum absolute/RMS logit differences. It scans
combined logs as bytes and decodes JSON lines as strict UTF-8 so clipped native
diagnostic text cannot hide a numerical failure. A top-1 mismatch reports the
first divergent position and both token IDs. The comparator rejects shortened
runs and wrong inputs. New packets include all four comparison commands
explicitly and retain binary/input identities and process receipts. Record any
numerical disagreement as a qualification failure for investigation.

Before review, bind the inert packet to the current dirty-source inventory and
SHA-256 of both binaries. The inventory includes the MoE overlay and local
CPU/CUDA build sources, manifests, lockfile and toolchain configuration.
It includes the example package's build script, its download module and the
CUDA sources compiled by that script.
It hashes working-tree bytes and records deleted source paths with a null
hash. The task-local reference probe is built from locked
llama.cpp `582eab71` and the continuation-reporting probe source, CPU-only,
without modifying `C:/llamacpp`. Packet `00ab6c5e` predates the reference
continuation fields. Its archived position-2 mismatch is replayed with the
comparator at `42deff05`. The current comparator rejects that older record.
The installed bundle at `9df0b73c` has a separate runtime identity.
[SOURCES](SOURCES.md) records the existing model's size, hash and path.

Edge's six model-free profile/template/output tests and CLI/API compilation are
software proof only. After successful Candle parity, select the next bounded
Edge qualification step explicitly: admit the exact candidate through its held
profile gate, then prove CLI/API plain chat, strict final JSON, cancellation,
unload/reload and a successful recovery request on CPU and CUDA. Preserve current
90-second API deadlines and all existing permission/tool gates. Source publication
must precede normal reviewed Edge pin/lock adoption. This first packet does not
grant that separate consumer acceptance, publication or package work.

Full native-checkpoint/Q8 production, Metal and 131,072-token context acceptance
remain outside the selected delivery. Native and other implemented storage
types retain their deterministic fixture scope.

## QAD-Q2 Windows CPU qualification

Use the explicit [QAD-Q2 CPU profile](q2-cpu-profile.json) for the published
9,535,455,392-byte `QAD-Q2_K_L` checkpoint. The Q4 default and retained
qualification receipts continue to use their original contract.

1. Supply the complete local GGUF from the pinned LiquidAI revision, a
   locked offline CPU Release Candle `lfm2-moe.exe`, and the static CPU
   reference probe. Keep the Candle source inventory, Cargo lock,
   toolchain and both compiler and Job results with the executable
   digest. Read back the same build inputs before sealing and at launch.
   Record the reviewed base and every live build input in the combined
   source inventory. Identify the selected router, metadata, Q2 projection
   and slot-merge changes and any other local source deltas included.
   The R18 component check used a debug executable. Retain the successor
   Release executable at a distinct path so older packet bindings remain
   recoverable. Reuse the reference Release link if preparation verifies its
   executable, pinned archive, materialized sources, CMake cache and
   owned build receipts.
2. Prepare a fresh packet directory. From the repository root, run the
   following with `$model`, `$candle`, `$reference`, `$archive`,
   `$cache`, `$buildReceipt` and `$packetDir` pointing to those local
   inputs and the fresh output directory.

~~~powershell
python -B tools/lfm2_moe/prepare_packet.py `
  --profile qad-q2-cpu --profile-lock docs/lfm2-moe/q2-cpu-profile.json `
  --model $model --candle-binary $candle --reference-binary $reference `
  --reference-archive $archive --reference-build-cache $cache `
  --reference-build-receipt $buildReceipt --output $packetDir
~~~

For the clean support build, also pass `--candle-build-receipt` and
`--candle-build-sha256` with the reviewed receipt path and digest. The
preparer and prelaunch check bind the claimed Git blobs and allow Git's
selected-tree Windows CRLF materialization. A fresh support build needs a
`candle.lfm2-moe.qad-q2-support-build.v2` receipt tying the observed
PowerShell payload, Job and producer identity to the Cargo command and
working directory, target metadata values and linked executable. The
archived R22 receipt remains readable by its pin for completed grades.
The launch checkout inventory binds the local protocol separately.

The preparer streams the full model hash, checks the directory prefix and
records Candle's estimate at 512 positions. Header-only tokenization verifies
both authored prompt ID sequences and continuation prefixes against the
actual GGUF and binds the embedded chat-template hash. The command cannot
launch a child inference lane. Review the resulting packet SHA-256, the exact
binary build receipts and source inventory before requesting runtime admission.

The reference build receipt uses schema
`candle.lfm2-moe.qad-q2-cpu-reference-build.v1`. Its `build`, `producer`
and `job` fields identify the link record and the two Windows owner
receipts by absolute path, byte length and SHA-256. The link record binds
`source` (archive, checked source, probe, and cache identities), `executable`,
`compiler`, `sdk`, the exact `configure_argv` and `link_argv`, and
their exit codes. Build the Release `candle-lfm2-moe-reference` target with
two jobs. Bind the retained link log by the same identity in `log`.
Preparation and readback reject a changed or unrelated link, executable or
Job record.

With the pinned MSVC and Ninja Multi-Config, set
`-DCMAKE_TRY_COMPILE_CONFIGURATION=Release` alongside the Release-only
configuration. In the R14 check, the default Debug compiler probe invoked
`/Zi` and stopped with `C1902`. Keep the same compiler and SDK for the
Release configure and link.

After source review and before the first child, revalidate the same packet with
the reviewed digest. Retain the successful result with the attempt.

~~~powershell
python -B tools/lfm2_moe/compare_probes.py `
  --q2-packet (Join-Path $packetDir 'packet.json') --packet-sha256 $reviewedSha256 `
  --check-inputs-only
~~~

This prelaunch command starts zero probes. It streams the full GGUF once and
checks both executables, the Job runner, the frozen cases and the tokenizer.
It also checks the sealed inventory's digest and recomputes its live source
entries, excluding Markdown under `docs/` so run status can advance
after sealing. Keep the checked build and grading inputs stable throughout
the attempt. Final grading uses the sealed inventory and actual Job receipts
to support historical regrading. It rehashes the full GGUF.

For a separately selected attempt, run only the four listed children in order
through `scripts/lfm2-vl/run-bounded-oracle.ps1` with the recorded
environment, path, arguments, memory cap, timeout, log and evidence path. Each
case uses the reference first and Candle second. Each process loads once,
checks prefill and teacher-forced cached decode, then clears the same loaded
model's cache and replays. The profile permits two CPU threads, a 512-position
context, eight probe positions per child and zero retries. Position 0 is
the prefill row. Positions 1–7 follow seven cached decode calls.

For each v2 reference child, apply the packet's exact `environment`
and pass `-QadQ2Reference` to the owned runner. The runner checks
`GGML_CPU_TILED_MM=1` and `GGML_CPU_TILED_MM_FORCE=0` in the environment
block before creating the process. Its Job receipt binds both values
and the runner hash. Grading requires an exact match. V1 packets like
`d9816038` remain readable for historical grading using their bound
runner bytes. Use a v2 packet for each fresh CPU launch.

The initial 24 GiB Job ceiling accounts for the 9.54 GB source, the
8,427,405,312-byte routed payload, and loader/cache/scratch headroom. The
previous 512-position estimate was 9,694,626,816 bytes. For the 128-row
prefill chunk, the selected-slot merge adds 4,194,304 bytes of F32 slot
values and at most 1,048,576 bytes of U32 scatter indices. Packet
preparation checks the successor estimate from the actual GGUF.
Require fresh host admission with at least 26 GiB available physical memory and 26 GiB commit
headroom before each child. Keep the two GiB between the ceiling and admission
floor, the 240-second child limit and the 1,020-second overall wall limit.
Retain the host admission and enforce the overall deadline in the controller.
Record the observed peak and release alongside the effective limits.
Use fresh stock admission or an exception approved for the exact packet.
A prior packet's allowance or worker census is historical. For a verified
GenAce worker exception, revalidate every worker at launch and retain
the current evidence with the unchanged memory, Job and deadline checks.
Record the admission decision, check for competing model and build
processes, and rehash the planned executable before each launch.
[F-0050 QAD-Q2 follow-up](../lfm2-vl/FAILURE_LOG.md#q-why-did-a-busy-host-block-the-24b-cpu-packet-with-ram-to-spare).

After the two arithmetic Jobs, grade them before launching Unicode. Require
exit 0 and `arithmetic-passed` from the first command. Use the second
command after both pairs for a full `passed` result.

~~~powershell
python -B tools/lfm2_moe/compare_probes.py `
  --q2-packet (Join-Path $packetDir 'packet.json') --packet-sha256 $reviewedSha256 `
  --arithmetic-only
python -B tools/lfm2_moe/compare_probes.py `
  --q2-packet (Join-Path $packetDir 'packet.json') --packet-sha256 $reviewedSha256
~~~

Both cases require identical top IDs at every position, finite selected
logits, maximum absolute cross-runtime difference at most 0.25 and RMS at
most 0.08. Each runtime's reset replay must reproduce its own selected logits
and top IDs exactly. These are predeclared acceptance ceilings for the
independent F32 CPU reduction schedules with identical packed Q2/Q4 weights.
On failure, the grader reports the aggregate logit errors, the first
position over the absolute ceiling, and the first top-token disagreement
when present. Position 0 is the prefill output.
Real-checkpoint acceptance still has to meet them. The comparator also checks
the four owned Job terminals, log hashes, serialized timestamps and Candle's
7,296 loaded packed expert matrices. The scope covers selected logits at
these exact probe IDs.

### Bounded CPU prefill trace

The GGUF example accepts `--prefill-trace <new-directory>` with a CPU prompt
and `--logit-probe-ids`. It observes the ordinary prefill with one prompt
chunk, writes little-endian F32 values and a manifest, and stops before
decode. The trace includes prompt embeddings, intermediate checkpoints in
layers 0–2 and block residuals within a 128 MiB output limit.

On the pinned llama.cpp graph, select callback names exactly to avoid
capturing reshaped views as separate outputs. In this graph the
`model.layers.{}.ffn_out-N` name labels the FFN-normalized input. Align it
with Candle's `ffn_norm-N`. Compare the selected final prefill logits in
each trace against its retained qualification log before grading upstream
boundaries.

## QAD-Q2 CUDA qualification

The Windows RTX 4090 [component suite](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r21-cuda-components-20261202/component-receipt.json)
covers packed routed projections, selected-slot order and tiny-GGUF
prefill, cached decode and reset. The example accepts `--cuda 0` with
`--reset-replay`, `--gguf` and `--context 512`. Its reset receipt records
the selected backend and the retained expert count and bytes.

The [R23 packet `fa4f3f94`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r23-verified-worker-20261202/cuda-final/packet.json)
binds the `d9816038` CPU comparison, CUDA executable, owner and grader.
The [arithmetic attempt](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r23-cuda-qualification-20261202/qualification-terminal.json)
consumed this packet. Reset and VRAM release passed. Arithmetic parity
failed, so Unicode remains gated on a fresh, repaired packet. The
[stock-only predecessor `87a9877a`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r23-work-20261202/cuda-final/packet.json)
and [original `680153ad` packet](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r22-recheck-20261202/cuda-candidate/packet.json)
are archived preparations. Use the fresh build verification and packet
preparation command below for the next build.

The [isolated layer-0 projection replay](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-prefill-position0-20261202/localization.json)
is the repair baseline. The [focused CUDA repair](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-shortconv-repair-20261202/fixtures-terminal.json)
uses the packed Q8_0 encoder and CPU-ordered reduction across activation
rows for F32 ShortConv input. On the retained 37 rows, all 2,368 scales,
75,776 codes and 227,328 projected values matched the CPU reference.
The one-row and three-row tail checks and neighboring Q4_K control
also passed. The [repaired packet `4d8de791`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-arithmetic-successor-20261202/packet-readback.json)
binds a locked offline Windows CUDA example and component tests from
one Git-base snapshot plus the six proven ShortConv files. The grader
rechecks those source bytes and retains the independent `d9816038` CPU
baseline. The full arithmetic and Unicode criteria below still apply.

### Current arithmetic-only checkpoint

The [local successor `547e7d5c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer0-connected-cuda-20261203/arithmetic/packet.json)
used the eight layer-0 source changes and captured both fresh release
links. All three focused CUDA regressions passed. The packet admitted
one arithmetic Job against CPU `d9816038`. The
[offline readback](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-layer0-connected-cuda-20261203/attempt-02/independent-arithmetic-readback.json)
reproduces exact reset and failed arithmetic. Position 0 already
exceeded the logit ceiling. A new GPU process at postflight and a
1,082 MiB rise from the admission baseline failed strict VRAM release
even though the Candle PID exited. Keep the arithmetic, reset and
postflight outcomes distinct when reviewing the retained logs.

The local successor uses its sealed arithmetic-only owner. The
checked-in owner below expects the two-case packet schema. A fresh
diagnostic can use `--prefill-trace <new-directory> --cuda 0
--prefill-trace-layers 2 --logit-probe-ids <ids>` on the same 37 token
IDs. CUDA requires a layer limit from one through three. The example
keeps the 128 MiB tensor payload ceiling and still executes the full
prefill for the final logits. Existing CPU trace calls keep their
capture scope unless a layer limit is supplied.

The R19 trace matched the qualified CPU token IDs, probe IDs and
prefill top ID. Its prefill logits differed by up to `0.46811`.
The [fresh CPU trace `a060486c`](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/cpu-trace-terminal.json)
matched the seven position-0 logits from `d9816038` bit-for-bit on the
same 37 tokens. Its terminal binds 56 tensors and clean Job release.
Verify the bounded CUDA trace reproduces the retained CUDA prefill
logits before localizing the first difference. If a postflight probe
fails after the Job completes, the [offline readback](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-prefill-observer-20261203/review-cuda-trace.py)
can recheck the exact dispatch, Job, log and endpoint from retained
files. That comparison preserves the failed resource verdict.

### Reproducing build provenance and the two-case packet

Before requesting launch approval for a retained repaired build, run
`python -B tools/lfm2_moe/verify_q2_cuda_build.py` with `--packet`,
`--packet-sha256`, `--producer-job` and `--producer-job-sha256`.
Use the nested `build-producer.job.json` from the same run. The audit
joins the observed Cargo command and parent process chain to both Job
receipts and checks the selected target and binary against the Cargo
log. The log and Cargo source paths corroborate the working directory.
The retained Job records omit a directly shared Job name and payload
argv. The [R24 audit](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-r24-intake-20261202/build-execution-audit-final.json)
cross-checked this evidence for `4d8de791`.

For a fresh ShortConv candidate build, copy the pinned Windows build
producer and Job runner from the retained
`qwen38-27b-text-preflight-20261127/artifacts` run into the new run
directory. The original producer SHA-256 is
`32e3365a39132cdae8f031445976047f24153dcf4d77c55343cc4a53e98b87b1`.
The original Job runner SHA-256 is
`6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9`. Apply
[the capture patch](../../tools/lfm2_moe/q2_cuda_build_owner.patch) to the
copies with `git -c core.autocrlf=false -C <run> apply --no-index <absolute-patch>`.
The verifier requires the exact patched tool hashes. The patch records
the named Job, the command it assigned, and the producer's observed
parent and payload without changing launch, resource or cleanup policy.

Reuse the pinned MSVC, SDK, Rust and CUDA environment from the
[repaired build bootstrap](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-cuda-arithmetic-successor-20261202/build-bootstrap.ps1).
Point the producer at the direct Python payload in the
[Windows fixture command](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-provenance-publish-20261202/native-fixture/run-fixture.ps1).
Use a separate, verified Git-free source snapshot and fresh absolute paths
for `--capture`, `--source`, `--cargo` and `--log`. Resolve them to
native Windows path spelling before invoking the producer. The payload runs the
two fixed locked, offline, two-job Cargo commands and records each actual
invocation, working directory, exit, linked artifact and running payload
hash. Reuse dependency outputs when appropriate, but use a target with
no cached selected example or component executable. Bind the Windows
producer and its named Job report as `producer` and `job`, the payload
script as `build`, and the capture JSON as `execution` in the usual
repaired build receipt. Keep the linked outputs, retained executable,
component proof and complete Cargo log available.

Run `python -B tools/lfm2_moe/verify_q2_cuda_build.py --build-receipt
<path> --build-sha256 <sha256> --cuda-binary <path>`. The verifier requires
both Cargo artifacts, the exact source and lock, and independent Job,
producer and payload agreement. To prepare the inert packet in the same
call, include `--output`, `--cpu-packet`, `--cpu-packet-sha256`,
`--cpu-receipt` and `--cpu-receipt-sha256`. New v3 packets bind the capture receipt and verifier source. Both the
direct prepare command and the wrapper enforce the same execution
checks. The Windows owner repeats them before admission or dispatch.
Historical v2 packets remain available for offline grading and audit.
Review the exact new packet before requesting launch approval. The
[native fixture](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-provenance-publish-20261202/native-fixture/fixture-terminal.json)
exercises capture and readback through the real MSVC and Job path with
two tiny fixture targets. A repeat in the same target
[refused the cached result](D:/Compact_Evidence/candle/runs/lfm25-24b-qad-q2-provenance-publish-20261202/native-fixture/cached-terminal.json).

Use [the Windows owner](../../scripts/lfm2-vl/q2_cuda_windows.py) with
`--packet`, `--packet-sha256`, `--approval` and `--approval-sha256`.
The reviewed `candle.qad-q2.cuda-slot-approval.v1` record binds one
packet, one attempt, zero retries, the exclusive slot and expiry, RTX
4090 UUID and driver, probe and tool digests, approved desktop client
identities, minimum free VRAM, absolute device ceiling and release
tolerance. The machine-wide UUID mutex covers both Jobs and grading.
The owner checks host and GPU admission before each dispatch. Stock host
admission allows its exact Python PID, executable path and creation time
and refuses competing Python, builds and model processes. For explicit
worker approval, include `host_worker_policy` with `mode` set to
`verified-genace`, the retained classifier identity (`path`, `bytes`,
`sha256`), and the exact reviewed `workers` list. Each worker record binds
`pid`, `parent_pid`, `executable` and `started_at_utc`. The retained
classifier must match the owner's pinned hash. The fresh classifier
readback must match the native Python census and contain only reviewed
workers plus the independently checked controller. Any new or changed
worker stops admission. The existing process and memory limits still apply.

The existing Job stop event handles a sample over the ceiling. Arithmetic
requires its Job, sampled residency and
explicit replay tokens, top IDs and logits before Unicode can begin.
Windows samples total device memory. The model log binds packed expert
bytes separately. Run the model-free regression with
`python -B scripts/lfm2-vl/test-q2-cuda-sequence.py`.

The grader requires exact top IDs and reset, maximum and RMS logit
ceilings `0.25` and `0.08`, and `7,296` packed expert matrices with
`8,427,405,312` packed bytes. Retain measured GPU residency and Job
cleanup for both cases. `q2_cuda.py --grade` remains the direct readback
for a single case's Job evidence.

---
AI-edited: 2026-11-13 | agent=Codex/root | task=lfm2-moe-prefill-review | change=document example package build inputs in the packet inventory
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-cpu-profile | change=record the inert CPU packet and selected-logit acceptance
AI-edited: 2026-12-01 | agent=Codex/root | task=qad-q2-packet-recheck | change=document prelaunch and grading readback with linked reference proof
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-r21-cpu-qualification | change=bind the reference tiling environment before launch
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-components | change=record packed CUDA component proof and production gate
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qad-q2-contracts | change=document the versioned reference launch and evidence contract
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qad-q2-contracts | change=document the exact retained-Candle-CPU CUDA workflow
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-qualification-recheck | change=document the support-build intake and the native ordering proof
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-cuda-work | change=record bounded qualification progress
AI-edited: 2026-12-02 | agent=Codex/root | task=r22-cpu-successor-cuda-owner | change=close clean CPU parity and bind the CUDA admission path
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-qad-q2-guards | change=record exact CUDA and build provenance evidence
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-cuda-worker-admission | change=document the packet-bound optional worker roster
AI-edited: 2026-12-02 | agent=Codex/root | task=r23-24b-cuda-arithmetic | change=mark the one-shot packet consumed and link its terminal
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-review | change=record the one-row CUDA contract and projection repair baseline
AI-edited: 2026-12-02 | agent=Codex/root | task=24b-qad-cuda-shortconv-repair | change=record scoped CUDA projection proof and the next full arithmetic gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-cuda-arithmetic-successor | change=bind repaired CUDA candidate and approval gate
AI-edited: 2026-12-02 | agent=Codex/root | task=qad-q2-shortconv-publish | change=publish the scoped CUDA repair and exact packet preparation
