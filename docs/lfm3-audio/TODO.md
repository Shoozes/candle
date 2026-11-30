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

## Standalone LFM3 text qualification

- Complete for the selected native BF16-storage/F32 scope on Windows CPU
  and RTX 4090. The frozen short and sliding cases passed all six stages
  and all four comparisons. The exact top IDs matched and all selected
  logits stayed within 0.001. Every Job released its process.
  [Terminal audit](D:/Compact_Evidence/candle/runs/lfm3-standalone-resource-gated-20261117/terminal-audit.json).

## LFM3 single-w3 follow-ups

- Next device gate, held until separately selected. The [CPU evidence handoff](TERNARY.md#verify-the-cpu-baseline-for-the-next-device-comparison)
  binds the checkpoint, sidecar, tied table, and five-position trace. Use
  the device-aware real packed loader and bind the exact CUDA executable,
  selected GPU, and unchanged CPU inputs before launch.
  Done when CUDA prefill and cached decode agree with the measured CPU
  trace, reset replay and packed device residency verify, and the bounded
  Job releases its processes. Admit GPU and host limits for that run.
- **Second priority — Windows CPU parity from the independent real bundle.**
  The [bundle producer](TERNARY.md#export-the-pinned-single-w3-windows-cpu-bundle)
  and byte readback are complete. Once fresh host admission passes, launch the
  [bound CPU runtime plan](D:/Compact_Evidence/candle/runs/lfm3-single-w3-real-export-20261130/runtime-plan.json)
  under the 8 GiB Job cap. Done when the bundle reproduces the accepted trace
  and reset, reports the expected dense and packed residency and shared table,
  and releases the Job. Keep the original shard out of the invocation.
  Broader precision adoption needs its own
  [capability comparison](TERNARY.md#bind-a-new-comparison-to-its-launches).
  Keep the 24 held-out cases sealed pending separate selection.
- A future [generic sensitivity replay](TERNARY.md#run-the-lfm3-17b-ffn-sensitivity-pilot)
  needs its own selection and a CPU completion record bound to the current
  producer and the same reference source bytes. The existing single-w3
  packet keeps its own admission.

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
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-mixed-runtime-publish | change=save the scoped packed CPU, evidence and parity handoff
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-evaluator-launch-bindings | change=close the evaluator binding prerequisite and retain the CPU run and sensitivity gates
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-sensitivity-replay-admission | change=close the model-free replay repair and retain the next CPU parity gate
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-w3-cpu-parity | change=close the CPU gate and retain the CUDA hold
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-proof-reseal | change=queue the resealed CPU proof and later evaluator prerequisites
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-cap-admission | change=close resealed CPU parity and route the next separately selected device gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-handoff | change=close the model-free source and receipt binding before the held CUDA gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-device-loader | change=focus remaining work on the CUDA executable and device qualification
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=queue only the remaining independent CPU parity check
