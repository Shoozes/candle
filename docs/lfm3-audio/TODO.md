# LFM3-Audio remaining work

No Candle implementation remains in the selected finite CPU-F32 TTS/ASR slice
or the October 29 WAV-padding repair. Completed criteria and proof are in
[HISTORY](HISTORY.md) and [STATUS](STATUS.md). The WAV repair was published at
`a213f04f1b404c5b404172c84223ca1776136ec2`; review/recheck found no new code
regression in that diff. The old proposal to create a SymbioVoice adapter is
superseded: its source already implements the opt-in adapter and retains Candle
`6a46737c`. Its owner records local acceptance at `075439d` and portable CPU
qualification bound to published `303dfa10`. Those remain consumer-owned results.
Do not repin it to `a213f04f` automatically. The documentation deliveries have
separate receipts in STATUS and change no model/package/deployment state or
consumer pin.

The portable receipt/catalog reconciliation is closed. [HISTORY](HISTORY.md)
records the verified registration and ownership resolution. No Candle
implementation, catalog repair or qualification packet remains in this slice.

## Next bounded Candle batch: LFM3 prompt contract breadth

1. Freeze eight fresh development cases, two each for abstention, parsing,
   tool arguments and tool results. For each case, pin an ordinary prompt
   and an explicit required-key variant with identical facts and answer
   values. Reuse the template and strict JSON grading from the
   [two-case prompt control](STATUS.md#lfm3-required-key-prompt-control).
2. Run the matched pairs on Windows CPU with BF16, the retained PTQ1
   projection and official Q4_K_M. Record exact structured answers,
   missing and extra fields, and extra text by family and backend.
3. Done when the result identifies where the key list improves schema
   completeness and where exact answers regress or stay the same. Use the
   result to decide whether to freeze a separate prompt qualification set.
   Preserve the original 24 held-out cases and baseline precision.

## Standalone LFM3 text qualification

- Next bounded Candle step: obtain exact authorization for the inert packet
  identified in the [snapshot receipt](D:/Compact_Evidence/candle/runs/lfm3-standalone-published-snapshot-20261115/summary.json),
  reverify its bindings and whole checkpoint, then perform
  fresh admission before the one finite attempt. The CPU and RTX 4090
  controller rehearsal used synthetic BF16 weights. Production is pending.
- Done when: all six bounded stages and four comparisons pass on the two
  frozen cases. Require exact top-token IDs and absolute probe-logit error
  at most `0.001`. Retain resource observations and clean terminal receipts.
  Stop on the first admission, execution, cleanup or comparison failure.
- Scope: standalone LFM3-1.7B native BF16 storage with F32 execution on
  Windows CPU and RTX 4090. Consumer pins and publication remain held.
  [Qualification packet and evidence](STATUS.md).

## Next bounded consumer step: voice gap/source-matrix review; not dispatched

- What/why: Reconcile the voice-specific Edge return, when available, with the
  existing `SV-KIT-PCM-001` matrix and `303dfa10` portable proof. Local portable
  acceptance leaves the missing Edge operations and exact MOSS acceptance open.
- Owner/when: SymbioVoice and Edge own this step in their current queues. Their
  live TODO/source identities determine readiness. This Candle reconciliation
  dispatches no consumer work and selects no supplier implementation.
- How: Use retained evidence to identify the first missing repeat/interleave
  operation, its exact source/binary binding or missing prerequisite, unchanged
  inputs/limits, PCM comparisons and resource/session cleanup observations.
  Preserve the accepted baseline and pins; keep multisegment, eviction/reload
  and cancellation/isolation as separate coverage rows.
- Done when: The consumer-owned matrix and model-free preflight plan identify
  each missing row's owner, prerequisites, evidence limits and later exact
  native-approval boundary. If the voice-specific return is unavailable, leave
  that dependency pending. Do not create a packet or repeat native proof.
- Verification: Read-only evidence/source comparison and model-free planning
  only. A single packaged Kitten request does not prove Edge repeat/interleave;
  the portable cancellation case was LFM3. Catalog closure does not qualify a
  clean OS VM, other Windows/GPU platforms, public release or Edge/MOSS gates.
  Model runs, package builds, installation, activation and push remain held.

Other capabilities require separate selection: GPU/lower precision/GGUF,
full reference-model tensor parity, broader quality/language evaluation,
streaming audio input, live interleaving/tools and model distribution.
None reopens the completed D1 milestone or changes its frozen packages.

---
AI-edited: 2026-10-29 | agent=Codex/root | task=lfm3-catalog-closure-publish | change=save the closed catalog gate and consumer-owned planning boundary
