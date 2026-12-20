# LFM3-Audio remaining work

## GenUni d1-2B decision dataset and held-out evaluation

Use the [three consumed development records](D:/Compact_Evidence/candle/runs/d1-2b-staged-bf16-20261220-01/genuni-development-decisions.jsonl)
and the [dataset manifest](D:/Compact_Evidence/candle/runs/d1-2b-staged-bf16-20261220-01/genuni-development-manifest.json).
GenUni owns dataset preparation and any separately authorized training.
GenAce owns the frozen independent rubric. Candle owns native inference
and the staged decision evaluator. Start with 8–12 development cases and
at least 24 fresh held-out cases, split by disjoint repository/revision
groups before tuning. Include positive arithmetic, necessary and irrelevant
missing facts, no-fit, unsupported scope, duplicate or reversed operands,
and incomplete citations. Each record must bind public source revision
and file/span hashes, available facts and units, allowed operations,
expected disposition, exact operands or missing facts, accepted/rejected
proposals and their verified outcomes. Keep held-out labels sealed.

Done when the split and provenance validate, all held-out records have
independent frozen rubric and exact evidence bindings, and the unchanged
staged F32 and BF16 CUDA policies are graded before any selected training.
Report exact disposition, source support, operand/missing-fact accuracy,
unsafe dispatch (must be zero), escalation on disagreement, median/p95
latency, peak host/GPU memory, and reset. Preserve the three consumed
results, all failures and the Qwen4 historical baseline. Training and
post-training evaluation require their own selected scope.
Fused projections and longer-context BF16 remain independent performance
gates. Image/video and additional typed readouts remain separate.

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

The raw bundle and unchanged GGUF passed the frozen Windows CPU comparison.
[GGUF-to-raw parity receipt](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/inference-gguf-7g/parity.json).

- **Awaiting GenUni producer — synthetic scale recovery exchange.**
  Candle's [paired export and native replay](TERNARY.md#check-a-recovery-checkpoint-exchange)
  passed with the local fixture. GenUni owns the scale-only fit and checkpoint
  reload. The producer return needs the synthetic parent digest, checkpoint
  digest, source and configuration identities, reload and terminal receipts,
  and two independently written raw PTQ1_0 payloads.
  Check the submitted bytes with `verify-scale-recovery-fixture` and inspect
  the producer receipt. Done when the receipt shows restored step `1` at
  scale `0.375`, the next rate-`0.5` update matches `0.4375` and projection
  `1778` in both branches, and the stale-state control gives `0.375` and `1524`.
  Both outputs must export the canonical derivative and reproduce the packed
  projection `2032` with all other parent bytes preserved.
  After the synthetic exchange, the real derivative needs its own native
  CPU trace against an independent reference using the same derivative and
  its own quality evidence. Compact execution and native generation require
  separate capability proof. Keep the 24-case lock sealed for exact replay
  and use a fresh final split for new policy choices.
- **Next Candle task — single-w3 GGUF CUDA numerical parity.** The
  [8 GiB synthetic capacity control](D:/Compact_Evidence/candle/runs/lfm3-gguf-cuda-capacity-8g-prep-20261130/closeout.json)
  held all 286 warmed allocations together and released. Bind a fresh model
  plan to the unchanged GGUF, exact CPU reference, current verifier, and
  runtime cohort. Select the model Job cap separately, retain the failed
  attempts, and use the [bounded CUDA runner](TERNARY.md#verify-an-owned-packed-cuda-run-offline)
  with fresh worker verification. Record the model's measured Job peak and
  sampled device usage. Keep the 24 held-out cases sealed. Done when
  all five top IDs match and all 40 selected logits are within `0.001` across
  prefill and cached decode, reset and packed GPU residency verify, and the Job
  releases its processes.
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
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-acceptance | change=record the offline proof and queue the independent real export
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-preflight-freshness | change=prioritize the held CUDA packet and specify fresh resource admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-raw-7g | change=select the lower-cap raw CPU plan and retain the admission blocker
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-verified-workers | change=close raw CPU parity and queue the separately admitted GGUF run
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-raw-parity | change=close GGUF CPU parity and retain the CUDA hold
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cuda | change=queue the sealed 4090 runtime after the passing build and CLI tests
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-recheck | change=bind the next 4090 run to the corrected verifier
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-stop-evidence | change=record the verified stop control for the pending 4090 run
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-native-admission | change=record the exact CUDA executable admission control
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-parity | change=record the Windows Job cap blocker and next allocation gate
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-reproduction | change=queue the bounded scale-derivative contract after closing runner reproduction
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-scale-derivative | change=close synthetic derivative admission and queue the one-projection exchange
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-review-cleanup | change=put the runnable synthetic exchange first and clarify the blocked CUDA prerequisites
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange | change=record the complete Candle-side proof and the remaining GenUni producer handoff
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange-intake | change=route the pending producer artifacts through the verified fixture intake
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-command-recheck | change=queue initialized allocation before numerical parity with a fresh verifier binding
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-initialized-allocation | change=advance the CUDA queue from measured capacity failure to a qualified memory change
AI-edited: 2026-12-20T19:32:43Z | agent=Codex/root | task=d1-2b-native | change=record Windows text decision qualification and quality gate
AI-edited: 2026-12-20T21:03:11Z | agent=Codex/root | task=d1-2b-staged-bf16 | change=bind staged decision and BF16 proof; retain independent evaluation gate
