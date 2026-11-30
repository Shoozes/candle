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

- **First priority — Windows CPU parity from the independent real bundle.**
  The [offline input binding](D:/Compact_Evidence/candle/runs/lfm3-single-w3-bundle-proof-20261130/input-binding.json)
  confirms the binary, source, all nine bundle members and saved Candle trace.
  Run the [frozen CPU plan](D:/Compact_Evidence/candle/runs/lfm3-single-w3-real-export-20261130/runtime-plan.json)
  after fresh stock host admission under the 8 GiB Job cap. The latest
  [census](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/worker-census-recheck.json)
  matched all 13 active Python workers to GenAce, with sufficient physical
  and commit headroom. Stock admission remains blocked. Concurrent use
  requires separate approval and fresh identity proof for each exact plan.
  Use `-Lane Raw` with the [ordered Windows runner](TERNARY.md#run-the-frozen-raw-and-gguf-cpu-traces).
  Done when four prefill rows and one decode row
  match all five top IDs and 40 selected logits within `0.001`, and the
  [offline verifier](TERNARY.md#verify-the-independent-cpu-bundle-trace)
  confirms cache reset, residency, the shared table, valid integer memory
  counters within the approved limits, and Job cleanup.
- **Second priority — GGUF CPU parity.** The GGUF route now uses the same
  CPU trace and cache checks. The [frozen GGUF plan](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/runtime-plan.json)
  and [input binding](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/input-binding.json)
  select the exact executable, package, and retained CPU trace. After the
  raw-bundle trace and a fresh stock GGUF preflight pass, run `-Lane Gguf`
  and compare all five top
  IDs and 40 selected logits within `0.001` and verify reset, dense and packed
  residency, the shared table, and Job cleanup. Keep the original shard
  out of the invocation and finish the comparison before changing precision.
- Next device gate, held until separately selected. The [CPU evidence handoff](TERNARY.md#verify-the-cpu-baseline-for-the-next-device-comparison)
  binds the checkpoint, sidecar, tied table, and five-position trace. Use
  the device-aware real packed loader and bind the exact CUDA executable,
  selected GPU, and unchanged CPU inputs before launch.
  Done when CUDA prefill and cached decode agree with the measured CPU
  trace, reset replay and packed device residency verify, and the bounded
  Job releases its processes. Admit GPU and host limits for that run.
- **Later milestone — constrained GGUF derivatives.** Preserve the pinned
  original bundle and qualify the unchanged GGUF first.
  A synthetic derivative must bind the parent, preserve roles, the tied
  table, transform and trit bytes, and permit only the declared FP16 scale
  changes. Run native parity before claiming support for the real container.
  GenUni owns training and checkpoint recovery after the exchange contract.
  Compact execution and native generation require their own capability proof.
  Preserve the 24-case lock for exact replay. Reserve a fresh final split
  for choices informed by those existing results.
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
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-bundle-run-proof | change=prioritize the bound CPU run and preserve the later contract boundary
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-gguf-baseline | change=queue native GGUF admission after verified conversion
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-package-review | change=make model-free native admission the next available implementation
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-native-gguf-admission | change=close native admission and queue the GGUF CPU trace
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cpu-trace | change=bind the GGUF trace command and retain the ordered inference gates
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-host-counter-verification | change=include validated resource counters in the frozen trace closeout
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-frozen-trace-order | change=route the next CPU attempt through the ordered runner
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-admission-recheck | change=record the live blocker and keep raw before GGUF
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-worker-census | change=record the verified worker census and exact admission decision
